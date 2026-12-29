//! Authenticated Arrow Flight imports and deltas. Only ADMIN may publish a new snapshot.
use super::*;
use arrow_flight::{decode::FlightRecordBatchStream, error::FlightError};
use futures_util::TryStreamExt;
use tg_core::ArrowEdgeOpts;
use tg_runtime::{ArrowPages, ArrowStream};
use tg_runtime::{ExecutionPlanner, ImportedGraph, LoadMode, PreflightOpts};
mod delta;
mod removals;

#[derive(Deserialize)]
#[serde(untagged)]
enum Upload {
    Edges(Box<PutEdgesSpec>),
    Remove(removals::Spec),
}

impl From<PutEdgesSpec> for Upload {
    fn from(spec: PutEdgesSpec) -> Self {
        Self::Edges(Box::new(spec))
    }
}

/// Limit decoded pages held at once. Deltas and attribute projections retain all pages.
const MAX_DOPUT_BUFFERED_BYTES: usize = 512 * 1024 * 1024;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct PutEdgesSpec {
    name: String,
    mode: Option<String>,
    expected_rows: Option<usize>,
    chunk_nodes: Option<usize>,
    host_limit_bytes: Option<usize>,
    scratch_limit_bytes: Option<usize>,
    retain_extra_properties: Option<bool>,
    #[serde(default = "default_true")]
    directed: bool,
    #[serde(default)]
    append: bool,
    #[serde(default)]
    seq_id: Option<i64>,
    #[serde(default)]
    src_col: Option<String>,
    #[serde(default)]
    dst_col: Option<String>,
    #[serde(default)]
    weight_col: Option<String>,
    #[serde(default)]
    timestamp_col: Option<String>,
    #[serde(default)]
    edge_type_col: Option<String>,
    #[serde(default)]
    edge_seq_id_col: Option<String>,
    #[serde(default)]
    num_nodes_hint: Option<usize>,
}

fn parse_put_spec(desc: Option<FlightDescriptor>) -> std::result::Result<Upload, Status> {
    let Some(d) = desc else {
        return Err(Status::invalid_argument(
            "DoPut requires a FlightDescriptor with graph path or JSON cmd",
        ));
    };
    if !d.cmd.is_empty() {
        if d.cmd.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
            return serde_json::from_slice(&d.cmd)
                .map_err(|e| Status::invalid_argument(format!("invalid DoPut JSON cmd: {}", e)));
        }
        let name = std::str::from_utf8(&d.cmd)
            .map_err(|e| Status::invalid_argument(format!("non-UTF8 DoPut cmd: {}", e)))?
            .trim()
            .to_string();
        if !name.is_empty() {
            return Ok(PutEdgesSpec {
                name,
                directed: true,
                append: false,
                ..Default::default()
            }
            .into());
        }
    }
    if let Some(first) = d.path.first() {
        let name = first.trim().to_string();
        if name.is_empty() {
            return Err(Status::invalid_argument(
                "DoPut graph name must not be empty",
            ));
        }
        let mut directed = true;
        let mut append = false;
        for flag in d.path.iter().skip(1) {
            match flag.as_str() {
                "undirected" => directed = false,
                "directed" => directed = true,
                "append" => append = true,
                _ => {}
            }
        }
        return Ok(PutEdgesSpec {
            name,
            directed,
            append,
            ..Default::default()
        }
        .into());
    }
    Err(Status::invalid_argument(
        "DoPut FlightDescriptor did not specify a target graph name",
    ))
}

impl PutEdgesSpec {
    fn begin(
        self,
        svc: &TideGraphFlightService,
        first: &RecordBatch,
        mode: LoadMode,
        cancel: tg_core::CancellationToken,
    ) -> ArrowStream {
        let inferred = |name: &str| {
            first
                .schema_ref()
                .index_of(name)
                .ok()
                .map(|_| name.to_string())
        };
        let limits = PreflightOpts {
            host_limit_bytes: self.host_limit_bytes,
            scratch_limit_bytes: self.scratch_limit_bytes,
            ..Default::default()
        };
        let opts = ArrowEdgeOpts {
            src_col: self.src_col.unwrap_or_else(|| "src".into()),
            dst_col: self.dst_col.unwrap_or_else(|| "dst".into()),
            weight_col: self.weight_col.or_else(|| inferred("weight")),
            timestamp_col: self.timestamp_col.or_else(|| inferred("timestamp_ms")),
            edge_type_col: self.edge_type_col,
            edge_seq_id_col: self.edge_seq_id_col,
            directed: self.directed,
            num_nodes_hint: self.num_nodes_hint,
            retain_extra_properties: self.retain_extra_properties.unwrap_or(true),
            chunk_nodes: self.chunk_nodes.unwrap_or(tg_core::DEFAULT_IPC_CHUNK_NODES),
            cache_dir: Some(svc.space_mgr.cache_dir().join("flight")),
            cancellation: cancel,
        };
        ExecutionPlanner::default().arrow_stream(opts, mode, limits, MAX_DOPUT_BUFFERED_BYTES)
    }
}

impl TideGraphFlightService {
    pub(super) async fn upload(
        &self,
        request: Request<Streaming<FlightData>>,
    ) -> std::result::Result<Response<BoxFlightStream<PutResult>>, Status> {
        // Pre-authenticate caller before reading payload stream:
        let principal = self
            .auth
            .authenticate_business(&request, ApiPermissions::WRITE)?;
        let mut peekable = request.into_inner().peekable();
        let first = Pin::new(&mut peekable)
            .peek()
            .await
            .ok_or_else(|| Status::invalid_argument("empty DoPut stream"))?
            .as_ref()
            .map_err(|e| Status::invalid_argument(format!("DoPut transport error: {}", e)))?;
        let spec = match parse_put_spec(first.flight_descriptor.clone())? {
            Upload::Remove(spec) => {
                if !principal.allows_space(&spec.space_id) {
                    return Err(Status::permission_denied("not authorized for this space"));
                }
                return self.remove_identities(spec, peekable).await;
            }
            Upload::Edges(spec) => *spec,
        };

        // Enforce space scope and full-replace ADMIN requirement BEFORE buffering incoming RecordBatches:
        if !principal.allows_space(&spec.name) {
            return Err(Status::permission_denied(format!(
                "principal '{}' is not authorized to write to space '{}'",
                principal.principal_id, spec.name
            )));
        }
        if !spec.append && !principal.has_permission(ApiPermissions::ADMIN) {
            return Err(Status::permission_denied(format!(
                "principal '{}' has 'write' permission (append=true allowed), but mounting or replacing space '{}' requires 'admin'",
                principal.principal_id, spec.name
            )));
        }

        if spec.name.trim().is_empty() || spec.name.trim() != spec.name {
            return Err(Status::invalid_argument(
                "expected a nonempty graph name without surrounding whitespace",
            ));
        }
        let mode = spec
            .mode
            .as_deref()
            .unwrap_or("auto")
            .parse::<LoadMode>()
            .map_err(tg_err_to_status)?;
        let worker_error =
            |e: tokio::task::JoinError| Status::internal(format!("DoPut worker failed: {e}"));
        let append_parent = if spec.append {
            if spec.mode.is_some()
                || spec.chunk_nodes.is_some()
                || spec.scratch_limit_bytes.is_some()
                || spec.num_nodes_hint.is_some()
                || spec.retain_extra_properties.is_some()
            {
                return Err(Status::invalid_argument(
                    "append does not accept graph import options",
                ));
            }
            // Pin the mount before decoding. A replacement or compaction while
            // pages are in flight invalidates the caller's numeric IDs.
            let manager = Arc::clone(&self.space_mgr);
            let name = spec.name.clone();
            let sp = tokio::task::spawn_blocking(move || manager.get_or_wake_space(&name))
                .await
                .map_err(worker_error)?
                .map_err(tg_err_to_status)?;
            let parent = sp.load();
            let next_seq = match spec.seq_id {
                Some(seq) if seq <= parent.applied_seq => {
                    return Err(Status::invalid_argument(
                        "append sequence must advance the parent watermark",
                    ));
                }
                Some(seq) => seq,
                None => parent
                    .applied_seq
                    .checked_add(1)
                    .ok_or_else(|| Status::out_of_range("append sequence overflow"))?,
            };
            Some((sp, parent, next_seq))
        } else {
            None
        };
        let mapped = peekable.map_err(|e| FlightError::ExternalError(Box::new(e)));
        let mut reader = FlightRecordBatchStream::new_from_flight_data(mapped);
        let next = |result: Option<std::result::Result<RecordBatch, FlightError>>| {
            result
                .transpose()
                .map_err(|e| Status::invalid_argument(format!("invalid Arrow Flight stream: {e}")))
        };
        let first = next(reader.next().await)?.ok_or_else(|| {
            Status::invalid_argument("DoPut requires a record batch, even for an empty graph")
        })?;
        let expected = spec.expected_rows;
        let mut seen = 0usize;
        let mut check = |batch: &RecordBatch| -> std::result::Result<(), Status> {
            seen = seen
                .checked_add(batch.num_rows())
                .filter(|&n| expected.is_none_or(|e| n <= e))
                .ok_or_else(|| Status::invalid_argument("DoPut exceeds expected_rows"))?;
            Ok(())
        };
        check(&first)?;
        let svc = self.clone();
        let cancel = tg_core::CancellationToken::default();
        let _guard = CancelOnDrop(cancel.clone());
        let space_info = if let Some((sp, parent, next_seq)) = append_parent {
            let mut pages = ArrowPages::new(spec.host_limit_bytes, MAX_DOPUT_BUFFERED_BYTES)
                .map_err(tg_err_to_status)?;
            pages.push(first).map_err(tg_err_to_status)?;
            while let Some(batch) = next(reader.next().await)? {
                check(&batch)?;
                pages.push(batch).map_err(tg_err_to_status)?;
            }
            verify_rows(seen, expected)?;
            tokio::task::spawn_blocking(move || {
                let mut spec = spec;
                spec.seq_id = Some(next_seq);
                let records = delta::decode(&spec, &mut pages)?;
                let segment = tg_core::MicroDeltaSegment::build(
                    next_seq,
                    &records,
                    &[],
                    &[],
                    parent.base.directed,
                )
                .map_err(tg_err_to_status)?;
                cancel.check().map_err(tg_err_to_status)?;
                let info = svc
                    .space_mgr
                    .commit_delta(
                        &sp,
                        &parent,
                        segment,
                        tg_core::DeltaKeys::new(&parent),
                        false,
                        &cancel,
                    )
                    .map_err(tg_err_to_status)?;
                let _ = svc.space_mgr.enforce_memory_budget(Some(&spec.name));
                Ok::<_, Status>(info)
            })
            .await
            .map_err(worker_error)??
        } else {
            let name = spec.name.clone();
            let seq = spec.seq_id.unwrap_or(0);
            let mut stream = spec.begin(&svc, &first, mode, cancel.clone());
            let mut page = first;
            loop {
                // Wait for decoding and bucket I/O before polling the next
                // batch. A disconnect drops the unpublished generation.
                stream = tokio::task::spawn_blocking(move || stream.push(page))
                    .await
                    .map_err(worker_error)?
                    .map_err(tg_err_to_status)?;
                let Some(batch) = next(reader.next().await)? else {
                    break;
                };
                check(&batch)?;
                page = batch;
            }
            verify_rows(seen, expected)?;
            tokio::task::spawn_blocking(move || {
                let graph = stream.finish()?;
                cancel.check()?;
                match graph {
                    ImportedGraph::Resident(csr) => {
                        svc.space_mgr.mount_space(&name, *csr, seq, None, None)
                    }
                    ImportedGraph::Catalog(cat) => {
                        svc.space_mgr.mount_disk_catalog(&name, cat, seq)
                    }
                }
            })
            .await
            .map_err(worker_error)?
            .map_err(tg_err_to_status)?
        };

        let payload =
            serde_json::to_vec(&space_info).map_err(|e| Status::internal(e.to_string()))?;
        let res = PutResult {
            app_metadata: Bytes::from(payload),
        };
        Ok(Response::new(Box::pin(futures_util::stream::once(async {
            Ok(res)
        }))))
    }
}

fn verify_rows(seen: usize, expected: Option<usize>) -> std::result::Result<(), Status> {
    if expected.is_some_and(|n| n != seen) {
        return Err(Status::invalid_argument(
            "DoPut row count differs from expected_rows",
        ));
    }
    Ok(())
}
