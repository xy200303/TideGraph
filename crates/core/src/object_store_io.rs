//! Apache `object_store` direct `GraphAr` Parquet reader (`--features object-store`).
//!
//! Reads standard Apache GraphAr `gar/v1` chunked Parquet graph directories directly from
//! `s3://`, `oss://` (Alibaba Cloud OSS S3-compatible), `cos://` (Tencent Cloud COS S3-compatible),
//! `http://` / `https://`, `file://`, and `memory://` URIs without intermediate local file downloads.

use std::collections::BTreeMap;
use std::sync::{
    Arc, OnceLock, RwLock,
    atomic::{AtomicU64, Ordering},
};

pub use crate::catalog::CatalogMeta as RemoteGraphArMeta;
use crate::catalog::CsrChunk;
use crate::error::{Error, Result};
use crate::graph::CsrGraph;

/// Application-level reads. Counts GET attempts and completed object bodies
/// (including manifests), not network headers or transport-level retries.
#[derive(Default)]
pub struct ObjectReadCounters {
    gets: AtomicU64,
    bytes: AtomicU64,
}

impl ObjectReadCounters {
    pub fn gets(&self) -> u64 {
        self.gets.load(Ordering::Relaxed)
    }

    pub fn body_bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }
}

/// True when `tg-core` was compiled with `--features object-store`.
#[inline]
pub const fn has_object_store_connector() -> bool {
    cfg!(feature = "object-store")
}

#[cfg(feature = "object-store")]
type Blob = bytes::Bytes;
#[cfg(not(feature = "object-store"))]
type Blob = Vec<u8>;

static SHARED_MEMORY_BLOB_STORE: OnceLock<RwLock<BTreeMap<String, Blob>>> = OnceLock::new();

fn mem_blobs() -> &'static RwLock<BTreeMap<String, Blob>> {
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
    #[cfg(feature = "object-store")]
    let data = bytes::Bytes::from(data);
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
    if p.is_empty() {
        return Err(Error::InvalidArgument("empty memory store prefix".into()));
    }
    guard.retain(|k, _| k != p && !k.strip_prefix(p).is_some_and(|tail| tail.starts_with('/')));
    Ok(())
}

#[cfg(feature = "object-store")]
mod imp {
    use super::*;

    use crate::catalog::adjacency::{Adjacency, read_adjacency};
    use arrow_array::Int64Array;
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

    fn parse_parquet_adj_bytes(data: Bytes) -> Result<Adjacency> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(data)?;
        let schema = Arc::clone(builder.schema());
        read_adjacency(&schema, builder.build()?)
    }

    fn store_error(e: object_store::Error) -> Error {
        Error::Io(std::io::Error::other(e.to_string()))
    }

    fn block_on<T: Send>(future: impl std::future::Future<Output = Result<T>> + Send) -> Result<T> {
        let run = move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(Error::Io)?;
            rt.block_on(future)
        };
        if tokio::runtime::Handle::try_current().is_ok() {
            std::thread::scope(|s| {
                s.spawn(run)
                    .join()
                    .map_err(|_| Error::Internal("object_store fetch thread panicked".into()))?
            })
        } else {
            run()
        }
    }

    pub(super) struct StoreHandle {
        source: Location,
        pub(super) counters: Option<Arc<ObjectReadCounters>>,
    }

    enum Location {
        Memory {
            prefix: String,
        },
        Dynamic {
            store: Arc<dyn ObjectStore>,
            prefix: String,
        },
    }

    impl Location {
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
    }

    impl StoreHandle {
        pub(super) fn resolve(uri: &str) -> Result<Self> {
            Ok(Self {
                source: Location::resolve(uri)?,
                counters: None,
            })
        }

        // Record an attempt even if the object is missing or the body is
        // incomplete. Only returned bytes from complete objects enter totals.
        fn measured<T>(
            &self,
            get: impl FnOnce() -> Result<T>,
            size: impl FnOnce(&T) -> usize,
        ) -> Result<T> {
            let Some(counters) = &self.counters else {
                return get();
            };
            counters.gets.fetch_add(1, Ordering::Relaxed);
            let value = get()?;
            counters
                .bytes
                .fetch_add(size(&value) as u64, Ordering::Relaxed);
            Ok(value)
        }

        // Process sidecars in the object stream. File size is hashed once,
        // independent of network chunking, with no extra whole-column buffer.
        pub(super) fn fingerprint(
            &self,
            path: &str,
            h: &mut crate::artifact::Fingerprint,
        ) -> Result<usize> {
            use futures_util::StreamExt;
            let missing = || Error::InvalidArgument(format!("missing remote graph file {path}"));
            match &self.source {
                Location::Memory { .. } => {
                    let data = self.fetch_bytes_blocking(path)?.ok_or_else(missing)?;
                    h.bytes(&data);
                    Ok(data.len())
                }
                Location::Dynamic { store, prefix } => {
                    let key = if prefix.is_empty() {
                        path.to_owned()
                    } else {
                        format!("{prefix}/{path}")
                    };
                    self.measured(
                        || {
                            block_on(async {
                                let data =
                                    store.get(&ObjPath::from(key)).await.map_err(store_error)?;
                                let expected = data.meta.size;
                                h.number(expected as u64);
                                let mut stream = data.into_stream();
                                let mut len = 0usize;
                                while let Some(chunk) = stream.next().await {
                                    let bytes = chunk.map_err(store_error)?;
                                    len = len
                                        .checked_add(bytes.len())
                                        .filter(|&size| size <= expected)
                                        .ok_or_else(|| {
                                            Error::InvalidArgument("object length changed".into())
                                        })?;
                                    h.file_bytes(&bytes);
                                }
                                if len != expected {
                                    return Err(Error::InvalidArgument("incomplete object".into()));
                                }
                                Ok(len)
                            })
                        },
                        |n| *n,
                    )
                }
            }
        }

        fn fetch_bytes_blocking(&self, rel_path: &str) -> Result<Option<Bytes>> {
            self.measured(
                || self.fetch(rel_path.trim_matches('/')),
                |data| data.as_ref().map_or(0, Bytes::len),
            )
        }

        fn fetch(&self, clean_rel: &str) -> Result<Option<Bytes>> {
            match &self.source {
                Location::Memory { prefix } => {
                    let full = if prefix.is_empty() {
                        clean_rel.to_string()
                    } else {
                        format!("{}/{}", prefix, clean_rel)
                    };
                    let guard = mem_blobs()
                        .read()
                        .map_err(|_| Error::Internal("memory object store lock poisoned".into()))?;
                    Ok(guard.get(&full).cloned())
                }
                Location::Dynamic { store, prefix } => {
                    let full = if prefix.is_empty() {
                        clean_rel.to_string()
                    } else {
                        format!("{}/{}", prefix, clean_rel)
                    };
                    let obj_path = ObjPath::from(full);
                    block_on(async {
                        match store.get(&obj_path).await {
                            Ok(res) => Ok(Some(res.bytes().await.map_err(store_error)?)),
                            Err(object_store::Error::NotFound { .. }) => Ok(None),
                            Err(e) => Err(store_error(e)),
                        }
                    })
                }
            }
        }
    }

    pub fn read_graphar_meta_uri(uri: &str) -> Result<RemoteGraphArMeta> {
        read_header(&StoreHandle::resolve(uri)?)
    }

    pub(super) fn read_header(handle: &StoreHandle) -> Result<RemoteGraphArMeta> {
        read_manifest(handle).map(|(meta, _)| meta)
    }

    pub(super) fn read_manifest(handle: &StoreHandle) -> Result<(RemoteGraphArMeta, Bytes)> {
        let yml_bytes = handle
            .fetch_bytes_blocking("tidegraph.graph.yml")?
            .ok_or_else(|| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "missing tidegraph.graph.yml",
                ))
            })?;
        let text = std::str::from_utf8(&yml_bytes).map_err(|e| {
            Error::InvalidArgument(format!("invalid UTF-8 in tidegraph.graph.yml: {}", e))
        })?;

        Ok((RemoteGraphArMeta::parse_graphar(text)?, yml_bytes))
    }

    pub fn load_graphar_chunk_uri(uri: &str, chunk_idx: usize) -> Result<CsrChunk> {
        let handle = StoreHandle::resolve(uri)?;
        read_chunk(&handle, &read_header(&handle)?, chunk_idx)
    }

    pub(super) fn read_chunk(
        handle: &StoreHandle,
        meta: &RemoteGraphArMeta,
        chunk_idx: usize,
    ) -> Result<CsrChunk> {
        if chunk_idx >= meta.num_chunks {
            return Err(Error::InvalidArgument(format!(
                "chunk_idx {} >= num_chunks {}",
                chunk_idx, meta.num_chunks
            )));
        }
        let start_node = chunk_idx * meta.chunk_nodes;
        let end_node = start_node
            .saturating_add(meta.chunk_nodes)
            .min(meta.num_nodes);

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
        let Adjacency {
            indices,
            weights,
            edge_types,
            edge_seq_ids,
            timestamps_ms,
        } = parse_parquet_adj_bytes(adj_bytes)?;

        let chunk = CsrChunk {
            chunk_idx,
            start_node,
            num_nodes: end_node - start_node,
            indptr,
            indices,
            weights,
            edge_types,
            edge_seq_ids,
            timestamps_ms,
        };
        meta.validate_chunk(&chunk)?;
        Ok(chunk)
    }

    /// Bind one object-store handle and one immutable header for the whole import.
    pub fn import_graphar_uri(uri: &str) -> Result<CsrGraph> {
        let handle = StoreHandle::resolve(uri)?;
        let meta = read_header(&handle)?;
        let graph = meta.assemble(
            |consume| {
                for index in 0..meta.num_chunks {
                    consume(read_chunk(&handle, &meta, index)?)?;
                }
                Ok(())
            },
            || {
                handle
                    .fetch_bytes_blocking("vertex/node/names.txt")?
                    .map(|b| crate::graphar::read_labels(&b[..], meta.num_nodes))
                    .transpose()
            },
            || {
                handle
                    .fetch_bytes_blocking("vertex/node/node_types.bin")?
                    .map(|b| crate::graphar::read_types(&b, meta.num_nodes))
                    .transpose()
            },
        )?;
        use crate::graphar::properties;
        let read = |name: &str, size: usize, rows: usize| -> Result<Option<crate::RecordBatch>> {
            if size == 0 {
                return Ok(None);
            }
            let data = handle
                .fetch_bytes_blocking(name)?
                .filter(|b| b.len() == size)
                .ok_or_else(|| Error::InvalidArgument(format!("missing or incomplete {name}")))?;
            properties::decode(std::io::Cursor::new(data), rows, None).map(Some)
        };
        graph
            .with_node_properties(read(
                properties::NODES,
                meta.node_properties_bytes,
                meta.num_nodes,
            )?)?
            .with_edge_properties(read(
                properties::EDGES,
                meta.edge_properties_bytes,
                meta.num_edges,
            )?)
    }
}

#[cfg(not(feature = "object-store"))]
mod imp {
    use super::*;

    pub(super) fn unavailable() -> Error {
        Error::BackendNotAvailable {
            backend: "object-store".into(),
            reason: "compile TideGraph with `--features object-store` for S3/OSS/COS/HTTP GraphAr access".into(),
        }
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

pub use imp::{import_graphar_uri, load_graphar_chunk_uri, read_graphar_meta_uri};

/// One object-store handle and one validated manifest for repeated scans.
/// Both passes read the same declared chunk layout, even if a writer
/// concurrently publishes another manifest at the URI.
pub struct RemoteGraphAr {
    #[cfg(feature = "object-store")]
    handle: imp::StoreHandle,
    meta: RemoteGraphArMeta,
}

impl RemoteGraphAr {
    pub fn open(uri: &str) -> Result<Self> {
        Self::open_observed(uri, None)
    }

    /// Attach counters before reading the manifest, including failed opens.
    pub fn open_observed(uri: &str, counters: Option<Arc<ObjectReadCounters>>) -> Result<Self> {
        #[cfg(feature = "object-store")]
        {
            let mut handle = imp::StoreHandle::resolve(uri)?;
            handle.counters = counters;
            let meta = imp::read_header(&handle)?;
            Ok(Self { handle, meta })
        }
        #[cfg(not(feature = "object-store"))]
        {
            let _ = (uri, counters);
            Err(imp::unavailable())
        }
    }

    pub fn meta(&self) -> &RemoteGraphArMeta {
        &self.meta
    }

    pub fn read_chunk(&self, index: usize) -> Result<CsrChunk> {
        #[cfg(feature = "object-store")]
        {
            imp::read_chunk(&self.handle, &self.meta, index)
        }
        #[cfg(not(feature = "object-store"))]
        {
            let _ = index;
            Err(imp::unavailable())
        }
    }

    /// Bind graph-wide metadata, including optional ID and property files.
    pub fn snapshot_header(&self, h: &mut crate::artifact::Fingerprint) -> Result<()> {
        #[cfg(feature = "object-store")]
        {
            // Parse and hash the very same object. A second GET could
            // observe a different version between validation and hashing.
            let (meta, manifest) = imp::read_manifest(&self.handle)?;
            if self.meta != meta {
                return Err(Error::InvalidArgument(
                    "remote GraphAr manifest changed".into(),
                ));
            }
            self.meta
                .graphar_identity(h, &manifest, |path, h| self.handle.fingerprint(path, h))
        }
        #[cfg(not(feature = "object-store"))]
        {
            let _ = h;
            Err(imp::unavailable())
        }
    }
}
