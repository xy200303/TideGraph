//! `Handshake`, `DoAction` (`ping`, `edit_snapshot`), and `ListActions` handlers.
#![allow(clippy::result_large_err)]

use super::{BoxFlightStream, TideGraphFlightService};
use arrow_flight::{
    Action, ActionType, Empty, HandshakeRequest, HandshakeResponse, Result as FlightActionResult,
};
use bytes::Bytes;
use tg_distributed::remote::command::EDIT_SNAPSHOT;
use tg_runtime::{has_object_store_backend, has_postgres_backend, has_redb_backend};
use tonic::{Request, Response, Status, Streaming};

impl TideGraphFlightService {
    pub(super) async fn handle_handshake(
        &self,
        request: Request<Streaming<HandshakeRequest>>,
    ) -> std::result::Result<Response<BoxFlightStream<HandshakeResponse>>, Status> {
        let _ = self.auth.authorize_ping(&request)?;
        let mut inbound = request.into_inner();
        let payload = if let Some(first) = inbound.message().await? {
            first.payload
        } else {
            Bytes::new()
        };
        let resp = HandshakeResponse {
            protocol_version: 0,
            payload,
        };
        Ok(Response::new(Box::pin(futures_util::stream::once(async {
            Ok(resp)
        }))))
    }

    pub(super) async fn handle_do_action(
        &self,
        request: Request<Action>,
    ) -> std::result::Result<Response<BoxFlightStream<FlightActionResult>>, Status> {
        if request.get_ref().r#type == EDIT_SNAPSHOT {
            return self.edit_snapshot(request).await;
        }
        let principal_opt = self.auth.authorize_ping(&request)?;
        let action = request.into_inner();
        let svc = self.clone();

        let body_bytes =
            tokio::task::spawn_blocking(move || -> std::result::Result<Vec<u8>, Status> {
                match action.r#type.as_str() {
                    "ping" => {
                        let space_names: Vec<String> = match principal_opt {
                            Some(ref p) => svc
                                .space_mgr
                                .list_spaces()
                                .map(|v| {
                                    v.into_iter()
                                        .filter(|s| p.allows_space(&s.space_id))
                                        .map(|s| s.space_id)
                                        .collect()
                                })
                                .unwrap_or_default(),
                            None => Vec::new(),
                        };
                        let resp = serde_json::json!({
                            "status": "ok",
                            "version": env!("CARGO_PKG_VERSION"),
                            "engine": svc.default_engine.as_str(),
                            "spaces": space_names,
                            "has_postgres": has_postgres_backend(),
                            "has_redb": has_redb_backend(),
                            "has_object_store": has_object_store_backend(),
                            "has_meta_store": svc.meta_store.is_some(),
                        });
                        serde_json::to_vec(&resp).map_err(|e| Status::internal(e.to_string()))
                    }
                    other => Err(Status::unimplemented(format!(
                        "Flight DoAction '{}' is not supported; use strongly-typed TideGraphService gRPC on the same port",
                        other
                    ))),
                }
            })
            .await
            .map_err(|e| Status::internal(format!("action worker panicked: {}", e)))??;

        let out = FlightActionResult {
            body: Bytes::from(body_bytes),
        };
        Ok(Response::new(Box::pin(futures_util::stream::once(async {
            Ok(out)
        }))))
    }

    pub(super) async fn handle_list_actions(
        &self,
        request: Request<Empty>,
    ) -> std::result::Result<Response<BoxFlightStream<ActionType>>, Status> {
        let _ = self.auth.authorize_ping(&request)?;
        let actions = vec![
            Ok(ActionType {
                r#type: EDIT_SNAPSHOT.into(),
                description: "Get the parent revision for a write-authorized edge removal".into(),
            }),
            Ok(ActionType {
                r#type: "ping".into(),
                description:
                    "Return server version, active engine, capabilities, and mounted space IDs"
                        .into(),
            }),
        ];
        Ok(Response::new(Box::pin(futures_util::stream::iter(actions))))
    }
}
