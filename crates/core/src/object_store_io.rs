//! Apache `object_store` direct `GraphAr` Parquet reader (`--features object-store`).
//!
//! Reads standard Apache GraphAr `gar/v1` chunked Parquet graph directories directly from
//! `s3://`, `oss://` (Alibaba Cloud OSS S3-compatible), `cos://` (Tencent Cloud COS S3-compatible),
//! `http://` / `https://`, `file://`, and `memory://` URIs without intermediate local file downloads.

use std::collections::BTreeMap;
use std::sync::{OnceLock, RwLock};

use crate::catalog::CsrChunk;
use crate::error::{Error, Result};
use crate::graph::CsrGraph;

/// True when `tg-core` was compiled with `--features object-store`.
#[inline]
pub const fn has_object_store_connector() -> bool {
    cfg!(feature = "object-store")
}

static SHARED_MEMORY_BLOB_STORE: OnceLock<RwLock<BTreeMap<String, Vec<u8>>>> = OnceLock::new();

fn mem_blobs() -> &'static RwLock<BTreeMap<String, Vec<u8>>> {
    SHARED_MEMORY_BLOB_STORE.get_or_init(|| RwLock::new(BTreeMap::new()))
}

/// Stage an in-memory object at `memory://<bucket>/<key>` for deterministic offline testing
/// of `import_graphar_uri` and distributed `GraphAr` shard loading.
pub fn put_memory_object(uri: &str, data: Vec<u8>) -> Result<()> {
    let key = uri
        .strip_prefix("memory://")
        .ok_or_else(|| {
            Error::InvalidArgument("put_memory_object URI must start with 'memory://'".into())
        })?
        .trim_matches('/')
        .to_string();
    let mut guard = mem_blobs()
        .write()
        .map_err(|_| Error::Internal("memory object store lock poisoned".into()))?;
    guard.insert(key, data);
    Ok(())
}

/// Clear all staged objects under `memory://<prefix>`.
pub fn clear_memory_objects(prefix: &str) -> Result<()> {
    let p = prefix
        .strip_prefix("memory://")
        .unwrap_or(prefix)
        .trim_matches('/');
    let mut guard = mem_blobs()
        .write()
        .map_err(|_| Error::Internal("memory object store lock poisoned".into()))?;
    guard.retain(|k, _| !k.starts_with(p));
    Ok(())
}

#[cfg(feature = "object-store")]
mod imp {
    use super::*;
    use std::sync::Arc;

    use arrow_array::{Float32Array, Int64Array, UInt16Array, UInt32Array};
    use bytes::Bytes;
    use object_store::ObjectStore;
    use object_store::aws::AmazonS3Builder;
    use object_store::http::HttpBuilder;
    use object_store::local::LocalFileSystem;
    use object_store::path::Path as ObjPath;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    fn parse_parquet_i64_bytes(data: Bytes) -> Result<Vec<i64>> {
        let reader = ParquetRecordBatchReaderBuilder::try_new(data)?.build()?;
        let mut out = Vec::new();
        for b in reader {
            let batch = b?;
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| Error::InvalidArgument("expected Int64 offset column".into()))?;
            out.extend_from_slice(col.values());
        }
        Ok(out)
    }

    type ParsedAdjChunk = (Vec<u32>, Vec<f32>, Option<Vec<u16>>, Option<Vec<i64>>);

    fn parse_parquet_adj_bytes(data: Bytes) -> Result<ParsedAdjChunk> {
        let reader = ParquetRecordBatchReaderBuilder::try_new(data)?.build()?;
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        let mut edge_types: Option<Vec<u16>> = None;
        let mut edge_seqs: Option<Vec<i64>> = None;
        for b in reader {
            let batch = b?;
            let schema = batch.schema();
            let dst = batch
                .column(0)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| {
                    Error::InvalidArgument("expected UInt32 destination column".into())
                })?;
            let wt = batch
                .column(1)
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| Error::InvalidArgument("expected Float32 weight column".into()))?;
            indices.extend_from_slice(dst.values());
            weights.extend_from_slice(wt.values());
            if let Ok(et_i) = schema.index_of("edge_type")
                && let Some(col) = batch.column(et_i).as_any().downcast_ref::<UInt16Array>()
            {
                edge_types
                    .get_or_insert_with(Vec::new)
                    .extend_from_slice(col.values());
            }
            if let Ok(sq_i) = schema.index_of("edge_seq_id")
                && let Some(col) = batch.column(sq_i).as_any().downcast_ref::<Int64Array>()
            {
                edge_seqs
                    .get_or_insert_with(Vec::new)
                    .extend_from_slice(col.values());
            }
        }
        Ok((indices, weights, edge_types, edge_seqs))
    }

    enum StoreHandle {
        Memory {
            prefix: String,
        },
        Dynamic {
            store: Arc<dyn ObjectStore>,
            prefix: String,
        },
    }

    impl StoreHandle {
        fn resolve(uri: &str) -> Result<Self> {
            let trimmed = uri.trim().trim_end_matches('/');
            if let Some(rest) = trimmed.strip_prefix("memory://") {
                return Ok(Self::Memory {
                    prefix: rest.trim_matches('/').to_string(),
                });
            }
            if let Some(local) = trimmed.strip_prefix("file://") {
                let fs_store = LocalFileSystem::new();
                return Ok(Self::Dynamic {
                    store: Arc::new(fs_store),
                    prefix: local.trim_start_matches('/').to_string(),
                });
            }
            if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
                let store = HttpBuilder::new().with_url(trimmed).build().map_err(|e| {
                    Error::Io(std::io::Error::other(format!(
                        "HTTP object_store error: {}",
                        e
                    )))
                })?;
                return Ok(Self::Dynamic {
                    store: Arc::new(store),
                    prefix: String::new(),
                });
            }
            for (scheme, endpoint_env) in [
                ("s3://", "AWS_ENDPOINT"),
                ("oss://", "OSS_ENDPOINT"),
                ("cos://", "COS_ENDPOINT"),
            ] {
                if let Some(rest) = trimmed.strip_prefix(scheme) {
                    let (bucket, key_prefix) = match rest.split_once('/') {
                        Some((b, p)) => (b, p.trim_matches('/')),
                        None => (rest, ""),
                    };
                    if bucket.is_empty() {
                        return Err(Error::InvalidArgument(format!(
                            "missing bucket name in object store URI '{}'",
                            uri
                        )));
                    }
                    let mut builder = AmazonS3Builder::from_env().with_bucket_name(bucket);
                    if let Ok(ep) =
                        std::env::var(endpoint_env).or_else(|_| std::env::var("AWS_ENDPOINT_URL"))
                        && !ep.trim().is_empty()
                    {
                        builder = builder.with_endpoint(ep).with_allow_http(true);
                    }
                    let store = builder.build().map_err(|e| {
                        Error::Io(std::io::Error::other(format!(
                            "S3/OSS/COS object_store error: {}",
                            e
                        )))
                    })?;
                    return Ok(Self::Dynamic {
                        store: Arc::new(store),
                        prefix: key_prefix.to_string(),
                    });
                }
            }

            // Treat bare local filesystem paths as `LocalFileSystem` fallback:
            let p = std::path::Path::new(trimmed);
            if p.exists() {
                let store = LocalFileSystem::new_with_prefix(p).map_err(|e| {
                    Error::Io(std::io::Error::other(format!(
                        "local object_store error: {}",
                        e
                    )))
                })?;
                return Ok(Self::Dynamic {
                    store: Arc::new(store),
                    prefix: String::new(),
                });
            }

            Err(Error::InvalidArgument(format!(
                "unsupported object store URI '{}' (expected s3://, oss://, cos://, http(s)://, file://, or memory://)",
                uri
            )))
        }

        fn fetch_bytes_blocking(&self, rel_path: &str) -> Result<Option<Bytes>> {
            let clean_rel = rel_path.trim_matches('/');
            match self {
                Self::Memory { prefix } => {
                    let full = if prefix.is_empty() {
                        clean_rel.to_string()
                    } else {
                        format!("{}/{}", prefix, clean_rel)
                    };
                    let guard = mem_blobs()
                        .read()
                        .map_err(|_| Error::Internal("memory object store lock poisoned".into()))?;
                    Ok(guard.get(&full).cloned().map(Bytes::from))
                }
                Self::Dynamic { store, prefix } => {
                    let full = if prefix.is_empty() {
                        clean_rel.to_string()
                    } else {
                        format!("{}/{}", prefix, clean_rel)
                    };
                    let obj_path = ObjPath::from(full);
                    let store_cl = Arc::clone(store);
                    let run_get = move || -> Result<Option<Bytes>> {
                        let rt = tokio::runtime::Builder::new_current_thread()
                            .enable_all()
                            .build()
                            .map_err(|e| Error::Io(std::io::Error::other(e.to_string())))?;
                        rt.block_on(async move {
                            match store_cl.get(&obj_path).await {
                                Ok(res) => {
                                    let b = res.bytes().await.map_err(|e| {
                                        Error::Io(std::io::Error::other(e.to_string()))
                                    })?;
                                    Ok(Some(b))
                                }
                                Err(object_store::Error::NotFound { .. }) => Ok(None),
                                Err(other) => {
                                    Err(Error::Io(std::io::Error::other(other.to_string())))
                                }
                            }
                        })
                    };
                    if tokio::runtime::Handle::try_current().is_ok() {
                        std::thread::scope(|s| {
                            s.spawn(run_get).join().map_err(|_| {
                                Error::Internal("object_store fetch thread panicked".into())
                            })?
                        })
                    } else {
                        run_get()
                    }
                }
            }
        }
    }

    /// Metadata header parsed from `tidegraph.graph.yml` inside an object-store GraphAr root.
    #[derive(Debug, Clone)]
    pub struct RemoteGraphArMeta {
        pub num_nodes: usize,
        pub num_edges: usize,
        pub chunk_nodes: usize,
        pub num_chunks: usize,
        pub directed: bool,
    }

    pub fn read_graphar_meta_uri(uri: &str) -> Result<RemoteGraphArMeta> {
        let handle = StoreHandle::resolve(uri)?;
        let yml_bytes = handle
            .fetch_bytes_blocking("tidegraph.graph.yml")?
            .ok_or_else(|| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("tidegraph.graph.yml not found at '{}'", uri),
                ))
            })?;
        let text = std::str::from_utf8(&yml_bytes).map_err(|e| {
            Error::InvalidArgument(format!("invalid UTF-8 in tidegraph.graph.yml: {}", e))
        })?;

        let mut vertex_num: Option<usize> = None;
        let mut edge_num: usize = 0;
        let mut chunk_nodes: Option<usize> = None;
        let mut num_chunks: Option<usize> = None;
        let mut directed = true;

        for line in text.lines() {
            if let Some((k, v)) = line.split_once(':') {
                let val = v.trim();
                match k.trim() {
                    "vertex_num" => vertex_num = val.parse().ok(),
                    "edge_num" => edge_num = val.parse().unwrap_or(0),
                    "chunk_nodes" => chunk_nodes = val.parse().ok(),
                    "num_chunks" => num_chunks = val.parse().ok(),
                    "directed" => directed = val != "false",
                    _ => {}
                }
            }
        }
        let total_nodes = vertex_num.ok_or_else(|| {
            Error::InvalidArgument("missing vertex_num in remote tidegraph.graph.yml".into())
        })?;
        let c_nodes = chunk_nodes.unwrap_or_else(|| total_nodes.max(1)).max(1);
        let c_count = num_chunks.unwrap_or_else(|| {
            if total_nodes == 0 {
                0
            } else {
                total_nodes.div_ceil(c_nodes)
            }
        });
        Ok(RemoteGraphArMeta {
            num_nodes: total_nodes,
            num_edges: edge_num,
            chunk_nodes: c_nodes,
            num_chunks: c_count,
            directed,
        })
    }

    /// Read a single `GraphAr` partition chunk `chunk_idx` directly from `s3://`, `oss://`, `cos://`, or `memory://`.
    pub fn load_graphar_chunk_uri(uri: &str, chunk_idx: usize) -> Result<CsrChunk> {
        let meta = read_graphar_meta_uri(uri)?;
        if chunk_idx >= meta.num_chunks {
            return Err(Error::InvalidArgument(format!(
                "chunk_idx {} >= num_chunks {}",
                chunk_idx, meta.num_chunks
            )));
        }
        let handle = StoreHandle::resolve(uri)?;
        let start_node = chunk_idx * meta.chunk_nodes;
        let end_node = ((chunk_idx + 1) * meta.chunk_nodes).min(meta.num_nodes);

        let off_rel = format!(
            "edge/node_sim_node/ordered_by_source/offset/chunk{}.parquet",
            chunk_idx
        );
        let adj_rel = format!(
            "edge/node_sim_node/ordered_by_source/adj_list/chunk{}.parquet",
            chunk_idx
        );

        let off_bytes = handle.fetch_bytes_blocking(&off_rel)?.ok_or_else(|| {
            Error::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("missing remote GraphAr offset chunk '{}'", off_rel),
            ))
        })?;
        let adj_bytes = handle.fetch_bytes_blocking(&adj_rel)?.ok_or_else(|| {
            Error::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("missing remote GraphAr adj_list chunk '{}'", adj_rel),
            ))
        })?;

        let indptr = parse_parquet_i64_bytes(off_bytes)?;
        let (indices, weights, edge_types, edge_seq_ids) = parse_parquet_adj_bytes(adj_bytes)?;

        Ok(CsrChunk {
            chunk_idx,
            start_node,
            num_nodes: end_node - start_node,
            indptr,
            indices,
            weights,
            edge_types,
            edge_seq_ids,
        })
    }

    /// Import an Apache `GraphAr` dataset directly from an object store URI (`s3://`, `oss://`, `cos://`, `http(s)://`, `file://`, `memory://`).
    pub fn import_graphar_uri(uri: &str) -> Result<CsrGraph> {
        let meta = read_graphar_meta_uri(uri)?;
        let handle = StoreHandle::resolve(uri)?;
        let mut indptr = Vec::with_capacity(meta.num_nodes + 1);
        indptr.push(0_i64);
        let mut indices = Vec::with_capacity(meta.num_edges);
        let mut weights = Vec::with_capacity(meta.num_edges);
        let mut edge_types: Option<Vec<u16>> = None;
        let mut edge_seqs: Option<Vec<i64>> = None;
        let mut running = 0_i64;

        for chunk_idx in 0..meta.num_chunks {
            let off_rel = format!(
                "edge/node_sim_node/ordered_by_source/offset/chunk{}.parquet",
                chunk_idx
            );
            let adj_rel = format!(
                "edge/node_sim_node/ordered_by_source/adj_list/chunk{}.parquet",
                chunk_idx
            );
            let off_bytes = handle.fetch_bytes_blocking(&off_rel)?.ok_or_else(|| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("missing remote offset chunk {}", chunk_idx),
                ))
            })?;
            let adj_bytes = handle.fetch_bytes_blocking(&adj_rel)?.ok_or_else(|| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("missing remote adj_list chunk {}", chunk_idx),
                ))
            })?;
            let chunk_off = parse_parquet_i64_bytes(off_bytes)?;
            for w in chunk_off.windows(2) {
                running += w[1] - w[0];
                indptr.push(running);
            }
            let (c_idx, c_wt, c_et, c_sq) = parse_parquet_adj_bytes(adj_bytes)?;
            indices.extend_from_slice(&c_idx);
            weights.extend_from_slice(&c_wt);
            if let Some(et) = c_et {
                edge_types
                    .get_or_insert_with(|| Vec::with_capacity(meta.num_edges))
                    .extend_from_slice(&et);
            }
            if let Some(sq) = c_sq {
                edge_seqs
                    .get_or_insert_with(|| Vec::with_capacity(meta.num_edges))
                    .extend_from_slice(&sq);
            }
        }

        let names_opt = handle
            .fetch_bytes_blocking("vertex/node/names.txt")?
            .and_then(|b| {
                std::str::from_utf8(&b)
                    .ok()
                    .map(|s| s.lines().map(ToOwned::to_owned).collect::<Vec<_>>())
            })
            .filter(|v| v.len() == meta.num_nodes);

        let node_types_opt = handle
            .fetch_bytes_blocking("vertex/node/node_types.bin")?
            .filter(|b| b.len() == meta.num_nodes * 2)
            .map(|b| {
                b.chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect::<Vec<u16>>()
            });

        let total_edges = indices.len();
        CsrGraph::new_with_direction(meta.num_nodes, indptr, indices, weights, meta.directed)?
            .with_node_names(names_opt)?
            .with_node_types(node_types_opt)?
            .with_edge_types(edge_types.filter(|v| v.len() == total_edges))?
            .with_edge_seq_ids(edge_seqs.filter(|v| v.len() == total_edges))
    }
}

#[cfg(not(feature = "object-store"))]
mod imp {
    use super::*;

    fn unavailable() -> Error {
        Error::BackendNotAvailable {
            backend: "object-store".into(),
            reason: "compile TideGraph with `--features object-store` for S3/OSS/COS/HTTP GraphAr access".into(),
        }
    }

    #[derive(Debug, Clone)]
    pub struct RemoteGraphArMeta {
        pub num_nodes: usize,
        pub num_edges: usize,
        pub chunk_nodes: usize,
        pub num_chunks: usize,
        pub directed: bool,
    }

    pub fn read_graphar_meta_uri(_uri: &str) -> Result<RemoteGraphArMeta> {
        Err(unavailable())
    }

    pub fn load_graphar_chunk_uri(_uri: &str, _chunk_idx: usize) -> Result<CsrChunk> {
        Err(unavailable())
    }

    pub fn import_graphar_uri(_uri: &str) -> Result<CsrGraph> {
        Err(unavailable())
    }
}

pub use imp::{
    RemoteGraphArMeta, import_graphar_uri, load_graphar_chunk_uri, read_graphar_meta_uri,
};
