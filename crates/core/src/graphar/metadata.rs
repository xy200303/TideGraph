//! GraphAr vertex label I/O, compact vertex type parsing, and `gar/v1` YAML metadata emission.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use arrow_array::builder::StringBuilder;
use arrow_array::{Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use super::properties;
use crate::{Error, Result};

pub(super) fn validate_label(name: &str) -> Result<()> {
    if name.contains(['\r', '\n']) {
        return Err(Error::InvalidArgument(
            "node names cannot contain line breaks in this layout".into(),
        ));
    }
    Ok(())
}

pub(crate) fn write_label(out: &mut impl Write, name: &str) -> Result<()> {
    validate_label(name)?;
    writeln!(out, "{name}")?;
    Ok(())
}

pub(crate) fn visit_labels(
    mut reader: impl BufRead,
    total_nodes: usize,
    mut visit: impl FnMut(&str) -> Result<()>,
) -> Result<()> {
    // A catalog mount needs just the current key. The buffer grows to the
    // longest label and is reused for the rest of the stream.
    let mut line = String::new();
    let mut count = 0;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        if count == total_nodes {
            return Err(Error::InvalidArgument("excess node names".into()));
        }
        let name = match line.strip_suffix('\n') {
            Some(label) => label.strip_suffix('\r').unwrap_or(label),
            None => &line,
        };
        validate_label(name)?;
        visit(name)?;
        count += 1;
    }
    if count != total_nodes {
        return Err(Error::InvalidArgument("missing node name".into()));
    }
    Ok(())
}

pub(crate) fn read_labels(reader: impl BufRead, total_nodes: usize) -> Result<Vec<String>> {
    let mut labels = Vec::with_capacity(total_nodes);
    visit_labels(reader, total_nodes, |label| {
        labels.push(label.to_owned());
        Ok(())
    })?;
    Ok(labels)
}

pub(crate) fn read_optional_labels(path: &Path, total_nodes: usize) -> Result<Option<Vec<String>>> {
    if !path.try_exists()? {
        return Ok(None);
    }
    read_labels(BufReader::new(File::open(path)?), total_nodes).map(Some)
}

pub(crate) fn read_types(bytes: &[u8], total_nodes: usize) -> Result<Vec<u16>> {
    let (pairs, tail) = bytes.as_chunks::<2>();
    if !tail.is_empty() || pairs.len() != total_nodes {
        return Err(Error::InvalidArgument(
            "invalid node type column length".into(),
        ));
    }
    Ok(pairs.iter().copied().map(u16::from_le_bytes).collect())
}

pub(super) fn write_labels(path: &Path, names: &[String], total_nodes: usize) -> Result<()> {
    if names.len() != total_nodes {
        return Err(Error::InvalidArgument(
            "node names do not match vertex count".into(),
        ));
    }
    let mut writer = BufWriter::with_capacity(64 * 1024, File::create(path)?);
    for name in names {
        write_label(&mut writer, name)?;
    }
    writer.flush()?;
    Ok(())
}

pub(crate) struct GraphArMetadata {
    pub total_nodes: usize,
    pub counts: crate::EdgeCounts,
    pub chunk_nodes: usize,
    pub directed: bool,
    pub max_degree: u32,
    pub temporal: bool,
    pub edge_types: bool,
    pub edge_seq_ids: bool,
}

impl GraphArMetadata {
    pub(crate) fn write(self, root_dir: &Path, node_names_opt: Option<&[String]>) -> Result<()> {
        self.write_cancellable(
            root_dir,
            node_names_opt,
            &crate::CancellationToken::default(),
        )
    }

    pub(super) fn write_cancellable(
        self,
        root_dir: &Path,
        node_names_opt: Option<&[String]>,
        cancel: &crate::CancellationToken,
    ) -> Result<()> {
        cancel.check()?;
        let Self {
            total_nodes,
            counts,
            chunk_nodes,
            directed,
            max_degree,
            temporal,
            edge_types,
            edge_seq_ids,
        } = self;
        let num_chunks = total_nodes.div_ceil(chunk_nodes);
        let vertex_dir = root_dir.join("vertex").join("node");
        let vertex_id_dir = vertex_dir.join("id");
        fs::create_dir_all(&vertex_id_dir)?;

        let has_names = node_names_opt.is_some() || vertex_dir.join("names.txt").try_exists()?;
        let node_types = vertex_dir.join("node_types.bin").try_exists()?;
        let node_properties_bytes = properties::size(&root_dir.join(properties::NODES))?;
        let edge_properties_bytes = properties::size(&root_dir.join(properties::EDGES))?;
        let graph_yml = format!(
            "name: tidegraph\nvertices:\n  - node.vertex.yml\nedges:\n  - node_sim_node.edge.yml\nversion: gar/v1\nvertex_num: {}\nedge_num: {}\nchunk_nodes: {}\nnum_chunks: {}\ndirected: {}\nmax_degree: {}\ntimestamps_ms: {}\nnode_names: {has_names}\nnode_types: {node_types}\nedge_types: {edge_types}\nedge_seq_ids: {edge_seq_ids}\nnode_properties_bytes: {node_properties_bytes}\nedge_properties_bytes: {edge_properties_bytes}\ntg_layout: expanded-csr-v1\nlogical_edges: {}\nself_loops: {}\n",
            total_nodes,
            counts.entries,
            chunk_nodes,
            num_chunks,
            directed,
            max_degree,
            temporal,
            counts.logical,
            counts.self_loops
        );

        let disk_names_file = vertex_dir.join("names.txt");
        let mut disk_names = if node_names_opt.is_none() && disk_names_file.try_exists()? {
            Some(BufReader::new(File::open(&disk_names_file)?))
        } else {
            None
        };
        let with_names = disk_names.is_some() || node_names_opt.is_some();
        let mut label = String::new();
        let extra_name_prop = if with_names {
            "        - name: name\n          data_type: string\n          is_primary: false\n          is_nullable: false\n"
        } else {
            ""
        };
        let vertex_yml = format!(
            "type: node\nchunk_size: {}\nprefix: vertex/node/\nproperty_groups:\n  - prefix: id/\n    file_type: parquet\n    properties:\n      - name: id\n        data_type: int64\n        is_primary: true\n        is_nullable: false\n{}version: gar/v1\n",
            chunk_nodes, extra_name_prop
        );
        fs::write(root_dir.join("node.vertex.yml"), vertex_yml)?;

        let timestamp_property = if temporal {
            "          - name: timestamp_ms\n            data_type: int64\n            is_primary: false\n            is_nullable: false\n"
        } else {
            ""
        };
        let edge_yml = format!(
            "src_type: node\nedge_type: sim\ndst_type: node\nchunk_size: {}\nsrc_chunk_size: {}\ndst_chunk_size: {}\ndirected: {}\nprefix: edge/node_sim_node/\nadj_lists:\n  - ordered: true\n    aligned_by: src\n    prefix: ordered_by_source/\n    file_type: parquet\n    property_groups:\n      - prefix: adj_list/\n        file_type: parquet\n        properties:\n          - name: weight\n            data_type: float\n            is_primary: false\n            is_nullable: false\n{timestamp_property}version: gar/v1\n",
            chunk_nodes.saturating_mul(32),
            chunk_nodes,
            chunk_nodes,
            directed
        );
        fs::write(root_dir.join("node_sim_node.edge.yml"), edge_yml)?;

        fs::write(vertex_dir.join("vertex_count"), total_nodes.to_string())?;
        if let Some(names) = node_names_opt {
            write_labels(&disk_names_file, names, total_nodes)?;
        }

        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();
        let v_schema = if with_names {
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("name", DataType::Utf8, false),
            ]))
        } else {
            Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]))
        };

        for chunk_idx in 0..num_chunks {
            cancel.check()?;
            let start_node = chunk_idx * chunk_nodes;
            let end_node = ((chunk_idx + 1) * chunk_nodes).min(total_nodes);
            let ids: Vec<i64> = (start_node..end_node).map(|x| x as i64).collect();
            let mut cols: Vec<Arc<dyn Array>> = vec![Arc::new(Int64Array::from(ids))];
            if with_names {
                let len = end_node - start_node;
                let mut values = StringBuilder::with_capacity(len, len.saturating_mul(8));
                if let Some(names) = node_names_opt {
                    for name in &names[start_node..end_node] {
                        values.append_value(name);
                    }
                } else if let Some(reader) = &mut disk_names {
                    for _ in start_node..end_node {
                        label.clear();
                        if reader.read_line(&mut label)? == 0 {
                            return Err(Error::InvalidArgument("missing node name".into()));
                        }
                        let name = label.strip_suffix('\n').unwrap_or(&label);
                        let name = name.strip_suffix('\r').unwrap_or(name);
                        validate_label(name)?;
                        values.append_value(name);
                    }
                }
                cols.push(Arc::new(values.finish()));
            }
            let batch = RecordBatch::try_new(Arc::clone(&v_schema), cols)?;
            let v_file = File::create(vertex_id_dir.join(format!("chunk{}.parquet", chunk_idx)))?;
            let mut v_writer =
                ArrowWriter::try_new(v_file, Arc::clone(&v_schema), Some(props.clone()))?;
            v_writer.write(&batch)?;
            v_writer.close()?;
        }

        if let Some(reader) = &mut disk_names
            && !reader.fill_buf()?.is_empty()
        {
            return Err(Error::InvalidArgument("excess node names".into()));
        }
        fs::write(root_dir.join("tidegraph.graph.yml"), graph_yml)?;
        Ok(())
    }
}
