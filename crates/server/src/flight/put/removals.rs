//! The only write operation accepted here removes exact occurrences. It has
//! its own strict command, without the mount/append descriptor's "name".
#![allow(clippy::result_large_err)]
use super::MAX_DOPUT_BUFFERED_BYTES;
use crate::auth::ApiPermissions;
use crate::context::CancelOnDrop;
use crate::error::tg_err_to_status;
use crate::flight::{BoxFlightStream, TideGraphFlightService};
use arrow_flight::error::FlightError;
use arrow_flight::{
    Action, FlightData, PutResult, Result as FlightActionResult, decode::FlightRecordBatchStream,
};
use futures_util::{StreamExt, TryStreamExt};
use std::sync::{Arc, LazyLock};
use tg_core::{DeltaKeys, Error, GraphSnapshot, RemovalBatch, artifact::Fingerprint};
use tonic::{Request, Response, Status, Streaming};

type Checked<T> = std::result::Result<T, Status>;

pub(super) use tg_distributed::remote::command::Removal as Spec;
use tg_distributed::remote::command::{EditSnapshot, Inspect, REMOVE_EDGES, VERSION};

fn check_target(version: u16, name: &str) -> Checked<()> {
    if version != VERSION || name.is_empty() || name.trim() != name {
        return Err(Status::invalid_argument("expected v1 and a valid space_id"));
    }
    Ok(())
}

// A sequence watermark can repeat after a remount or a compaction. Scope
// local revisions to a single server process and space. This identifier does
// not grant access. Every request independently requires WRITE permission.
fn revision(name: &str, parent: &GraphSnapshot) -> Checked<String> {
    static INSTANCE: LazyLock<Option<[u8; 32]>> = LazyLock::new(|| {
        let mut bytes = [0; 32];
        getrandom::getrandom(&mut bytes).ok().map(|_| bytes)
    });
    let mut id = Fingerprint::new("tg/flight/edit-revision/v1");
    id.bytes(
        INSTANCE
            .as_ref()
            .ok_or_else(|| Status::internal("unavailable server identity"))?,
    );
    id.bytes(name.as_bytes());
    id.number(parent.local_revision());
    Ok(id.finish())
}

fn worker_error(error: tokio::task::JoinError) -> Status {
    Status::internal(format!("edge edit worker failed: {error}"))
}

impl TideGraphFlightService {
    pub(crate) async fn edit_snapshot(
        &self,
        request: Request<Action>,
    ) -> Checked<Response<BoxFlightStream<FlightActionResult>>> {
        let cmd: Inspect = serde_json::from_slice(&request.get_ref().body)
            .map_err(|_| Status::invalid_argument("invalid edit_snapshot command"))?;
        check_target(cmd.version, &cmd.space_id)?;
        self.auth
            .authorize_space(&request, ApiPermissions::WRITE, &cmd.space_id)?;
        let stats = &self.flight_counters.edits;
        stats.receive(request.get_ref());
        let manager = Arc::clone(&self.space_mgr);
        let body = tokio::task::spawn_blocking(move || {
            let space = manager
                .get_or_wake_space(&cmd.space_id)
                .map_err(tg_err_to_status)?;
            let parent = space.load();
            let token = revision(&cmd.space_id, &parent)?;
            serde_json::to_vec(&EditSnapshot {
                space_id: cmd.space_id,
                revision: token,
                applied_seq: parent.applied_seq,
                num_nodes: parent.effective_num_nodes,
                directed: parent.base.directed,
            })
            .map_err(|e| Status::internal(e.to_string()))
        })
        .await
        .map_err(worker_error)??;
        let reply = FlightActionResult { body: body.into() };
        stats.send(&reply);
        Ok(Response::new(Box::pin(futures_util::stream::once(async {
            Ok(reply)
        }))))
    }

    pub(super) async fn remove_identities(
        &self,
        spec: Spec,
        stream: futures_util::stream::Peekable<Streaming<FlightData>>,
    ) -> Checked<Response<BoxFlightStream<PutResult>>> {
        check_target(spec.version, &spec.space_id)?;
        if spec.op != REMOVE_EDGES
            || spec.expected_rows == 0
            || spec.parent_revision.len() != 64
            || !spec.parent_revision.bytes().all(|c| c.is_ascii_hexdigit())
        {
            return Err(Status::invalid_argument(
                "invalid remove_edges_by_id command",
            ));
        }

        // Pin exactly the version advertised before the caller resolved IDs.
        // The manager rechecks both the mount and the parent under its writer lock.
        let manager = Arc::clone(&self.space_mgr);
        let (space, parent, mut edit) = tokio::task::spawn_blocking(move || {
            let space = manager
                .get_or_wake_space(&spec.space_id)
                .map_err(tg_err_to_status)?;
            let parent = space.load();
            if revision(&spec.space_id, &parent)? != spec.parent_revision {
                return Err(Status::failed_precondition("stale edge removal parent"));
            }
            if spec.seq_id <= parent.applied_seq {
                return Err(Status::invalid_argument(
                    "removal sequence must advance the watermark",
                ));
            }
            let limit = spec
                .host_limit_bytes
                .unwrap_or(MAX_DOPUT_BUFFERED_BYTES)
                .min(MAX_DOPUT_BUFFERED_BYTES);
            let edit = RemovalBatch::new(
                spec.seq_id,
                parent.base.directed,
                spec.expected_rows,
                Arc::clone(parent.base.resource_budget()),
                limit,
            )
            .map_err(tg_err_to_status)?;
            Ok((space, parent, edit))
        })
        .await
        .map_err(worker_error)??;

        let stats = Arc::clone(&self.flight_counters.edits);
        let frames = stream
            .inspect_ok(move |frame| stats.receive(frame))
            .map_err(|e| FlightError::ExternalError(Box::new(e)));
        let mut reader = FlightRecordBatchStream::new_from_flight_data(frames);
        while let Some(page) = reader.next().await {
            let batch =
                page.map_err(|e| Status::invalid_argument(format!("invalid removal page: {e}")))?;
            // At most one decoded page is projected at a time. Transport EOF
            // and the exact expected row count are both required to commit.
            edit = tokio::task::spawn_blocking(move || edit.push(batch))
                .await
                .map_err(worker_error)?
                .map_err(tg_err_to_status)?;
        }
        drop(reader);
        let cancel = tg_core::CancellationToken::default();
        let _guard = CancelOnDrop(cancel.clone());
        let manager = Arc::clone(&self.space_mgr);
        let info = tokio::task::spawn_blocking(move || {
            let segment = edit.finish()?;
            let info = manager.commit_delta(
                &space,
                &parent,
                segment,
                DeltaKeys::new(&parent),
                false,
                &cancel,
            )?;
            let _ = manager.enforce_memory_budget(Some(space.space_id()));
            Ok::<_, Error>(info)
        })
        .await
        .map_err(worker_error)?
        .map_err(tg_err_to_status)?;
        let payload = serde_json::to_vec(&info).map_err(|e| Status::internal(e.to_string()))?;
        let reply = PutResult {
            app_metadata: payload.into(),
        };
        self.flight_counters.edits.send(&reply);
        Ok(Response::new(Box::pin(futures_util::stream::once(async {
            Ok(reply)
        }))))
    }
}
