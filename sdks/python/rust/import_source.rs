//! Graph source bindings. All admission decisions and statistics live in tg-runtime.
use super::{CsvEdgeOpts, Error, PathBuf, PyGraph, on_thread, tg, to_py_err};
use pyo3::prelude::*;

#[pyclass(name = "NativeImportSource")]
pub struct PyImportSource {
    kind: SourceKind,
}

enum SourceKind {
    Arrow(tg::ArrowPages, Box<tg::ArrowEdgeOpts>),
    Reader(Py<PyAny>, Box<tg::ArrowEdgeOpts>),
    Csv(PathBuf, Box<CsvEdgeOpts>),
    Pg {
        dsn: String,
        query: String,
        opts: Box<tg::PgEdgeOpts>,
    },
    Catalog {
        path: PathBuf,
        format: String,
        chunk_nodes: usize,
    },
}

impl PyImportSource {
    fn source(&self) -> tg::Result<tg::GraphSource<'_>> {
        Ok(match &self.kind {
            SourceKind::Arrow(pages, opts) => tg::GraphSource::Arrow {
                batches: pages.as_slice(),
                opts,
            },
            SourceKind::Reader(..) => {
                return Err(Error::Internal(
                    "Arrow reader requires a stream consumer".into(),
                ));
            }
            SourceKind::Csv(path, opts) => tg::GraphSource::Csv { path, opts },
            SourceKind::Pg { dsn, query, opts } => tg::GraphSource::Postgres { dsn, query, opts },
            SourceKind::Catalog {
                path,
                format,
                chunk_nodes,
            } => tg::GraphSource::Catalog(tg::CatalogSource::from_format(
                format,
                path,
                *chunk_nodes,
            )?),
        })
    }
}

#[pymethods]
impl PyImportSource {
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(data,src_col,dst_col,weight_col,timestamp_col,edge_type_col,edge_seq_id_col,directed,num_nodes,retain_extra_properties,chunk_nodes,cache_dir,cancellation=None))]
    fn arrow(
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        src_col: String,
        dst_col: String,
        weight_col: Option<String>,
        timestamp_col: Option<String>,
        edge_type_col: Option<String>,
        edge_seq_id_col: Option<String>,
        directed: bool,
        num_nodes: Option<usize>,
        retain_extra_properties: bool,
        chunk_nodes: usize,
        cache_dir: Option<String>,
        cancellation: Option<&super::PyCancellationToken>,
    ) -> PyResult<Self> {
        let opts = tg::ArrowEdgeOpts {
            src_col,
            dst_col,
            weight_col,
            timestamp_col,
            edge_type_col,
            edge_seq_id_col,
            directed,
            num_nodes_hint: num_nodes,
            retain_extra_properties,
            chunk_nodes,
            cache_dir: cache_dir.map(PathBuf::from),
            cancellation: super::batches::token(cancellation),
        };
        let kind = if data.hasattr("__arrow_c_stream__")?
            && !data.hasattr("__arrow_c_array__")?
            && !(data.hasattr("to_batches")? && data.hasattr("num_rows")?)
        {
            SourceKind::Reader(data.clone().unbind(), Box::new(opts))
        } else {
            let pages = super::zero_copy::extract_arrow_pages(py, data, &opts.cancellation)?;
            SourceKind::Arrow(pages, Box::new(opts))
        };
        Ok(Self { kind })
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(dsn,query,directed,direct_node_ids,num_nodes_hint,nodes_query,chunk_nodes,cache_dir,cancellation=None))]
    fn postgres(
        dsn: String,
        query: String,
        directed: bool,
        direct_node_ids: bool,
        num_nodes_hint: Option<usize>,
        nodes_query: Option<String>,
        chunk_nodes: usize,
        cache_dir: Option<String>,
        cancellation: Option<&super::PyCancellationToken>,
    ) -> Self {
        let opts = tg::PgEdgeOpts {
            directed,
            direct_node_ids,
            num_nodes_hint,
            nodes_query,
            chunk_nodes,
            cache_dir: cache_dir.map(PathBuf::from),
            cancellation: super::batches::token(cancellation),
        };
        Self {
            kind: SourceKind::Pg {
                dsn,
                query,
                opts: Box::new(opts),
            },
        }
    }

    #[staticmethod]
    fn catalog(path: String, format: String, chunk_nodes: usize) -> Self {
        Self {
            kind: SourceKind::Catalog {
                path: path.into(),
                format,
                chunk_nodes,
            },
        }
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(csv_path,has_header,delimiter,directed,src_col,dst_col,weight_col,nodes_csv,node_col,nodes_has_header,chunk_nodes,cache_dir,timestamp_col,cancellation=None))]
    fn csv(
        csv_path: String,
        has_header: bool,
        delimiter: &str,
        directed: bool,
        src_col: Option<String>,
        dst_col: Option<String>,
        weight_col: Option<String>,
        nodes_csv: Option<String>,
        node_col: Option<String>,
        nodes_has_header: bool,
        chunk_nodes: usize,
        cache_dir: Option<String>,
        timestamp_col: Option<String>,
        cancellation: Option<&super::PyCancellationToken>,
    ) -> PyResult<Self> {
        let [delimiter] = delimiter.as_bytes() else {
            return Err(to_py_err(Error::InvalidArgument(
                "CSV delimiter must be one byte".into(),
            )));
        };
        Ok(Self {
            kind: SourceKind::Csv(
                csv_path.into(),
                Box::new(CsvEdgeOpts {
                    has_header,
                    delimiter: *delimiter,
                    directed,
                    src_col,
                    dst_col,
                    weight_col,
                    timestamp_col,
                    nodes_path: nodes_csv.map(PathBuf::from),
                    node_col,
                    nodes_has_header,
                    chunk_nodes: chunk_nodes.max(1),
                    cache_dir: cache_dir.map(PathBuf::from),
                    cancellation: super::batches::token(cancellation),
                }),
            ),
        })
    }

    #[pyo3(signature=(mode,host_limit_bytes=None,scratch_limit_bytes=None))]
    fn import_graph(
        &self,
        py: Python<'_>,
        mode: &str,
        host_limit_bytes: Option<usize>,
        scratch_limit_bytes: Option<usize>,
    ) -> PyResult<PyGraph> {
        let mode = mode.parse::<tg::LoadMode>().map_err(to_py_err)?;
        let limits = tg::PreflightOpts {
            host_limit_bytes,
            scratch_limit_bytes,
            ..Default::default()
        };
        let planner = tg::ExecutionPlanner::default();
        if let SourceKind::Reader(data, opts) = &self.kind {
            let stream = planner.arrow_stream((**opts).clone(), mode, limits, usize::MAX);
            let stream = super::zero_copy::fold_arrow_stream(
                py,
                data.bind(py),
                &opts.cancellation,
                stream,
                tg::ArrowStream::push,
            )?;
            return on_thread(py, move || {
                Ok(PyGraph {
                    inner: stream.finish()?.into_graph(),
                })
            });
        }
        on_thread(py, || {
            let graph = planner.import(self.source()?, mode, &limits)?;
            Ok(PyGraph { inner: graph })
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(probe,max_probe_bytes,max_probe_rows,max_record_bytes,timeout_ms,host_limit_bytes,scratch_limit_bytes,target_op,algorithm=None,pg_plan_timeout_ms=None))]
    fn preflight(
        &self,
        py: Python<'_>,
        probe: &str,
        max_probe_bytes: usize,
        max_probe_rows: usize,
        max_record_bytes: usize,
        timeout_ms: u64,
        host_limit_bytes: Option<usize>,
        scratch_limit_bytes: Option<usize>,
        target_op: Option<&str>,
        algorithm: Option<&str>,
        pg_plan_timeout_ms: Option<u32>,
    ) -> PyResult<String> {
        // Explicit complete inspection requires a replayable slice. Import
        // does not call this path for a forward-only reader.
        let pages = if let SourceKind::Reader(data, opts) = &self.kind {
            Some((
                super::zero_copy::extract_arrow_pages(py, data.bind(py), &opts.cancellation)?,
                opts,
            ))
        } else {
            None
        };
        on_thread(py, || {
            let probe = match probe {
                "metadata" => tg::Probe::Metadata,
                "sample" => tg::Probe::Sample(tg::ProbeLimits {
                    max_bytes: max_probe_bytes,
                    max_rows: max_probe_rows,
                    max_record_bytes,
                    timeout: std::time::Duration::from_millis(timeout_ms),
                }),
                "complete" => tg::Probe::Complete { max_record_bytes },
                _ => {
                    return Err(Error::InvalidArgument(
                        "probe must be metadata, sample or complete".into(),
                    ));
                }
            };
            let target_op = tg::ImportTarget::from_request(target_op, algorithm)?;
            let opts = tg::PreflightOpts {
                probe,
                host_limit_bytes,
                scratch_limit_bytes,
                target_op,
                pg_plan_timeout_ms,
                ..Default::default()
            };
            let source = match &pages {
                Some((pages, opts)) => tg::GraphSource::Arrow {
                    batches: pages.as_slice(),
                    opts,
                },
                None => self.source()?,
            };
            tg::preflight_import(source, &opts)?.to_json()
        })
    }
}
