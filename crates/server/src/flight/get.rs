//! `ListFlights`, `GetFlightInfo`, `PollFlightInfo`, `GetSchema`, and `DoGet` handlers.
#![allow(clippy::result_large_err)]

use super::ticket::QueryTicket;
use super::{BoxFlightStream, TideGraphFlightService, sbm};
use crate::auth::ApiPermissions;
use crate::error::tg_err_to_status;
use crate::query::{execute_query_batch, statistics};
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::{
    Criteria, FlightData, FlightDescriptor, FlightEndpoint, FlightInfo, PollInfo, SchemaResult,
    Ticket,
};
use futures_util::TryStreamExt;
use std::sync::Arc;
use tonic::{Request, Response, Status};

impl TideGraphFlightService {
    pub(super) async fn list_flights_impl(
        &self,
        request: Request<Criteria>,
    ) -> std::result::Result<Response<BoxFlightStream<FlightInfo>>, Status> {
        let principal = self
            .auth
            .authenticate_business(&request, ApiPermissions::READ)?;
        let spaces = self.space_mgr.list_spaces().map_err(tg_err_to_status)?;

        let infos: Vec<std::result::Result<FlightInfo, Status>> = spaces
            .into_iter()
            .filter(|s| principal.allows_space(&s.space_id))
            .map(|s| {
                let ticket_json = serde_json::json!({
                    "graph": s.space_id,
                    "op": "degrees",
                })
                .to_string();
                Ok(FlightInfo::new()
                    .with_descriptor(FlightDescriptor::new_path(vec![s.space_id]))
                    .with_total_records(s.num_nodes as i64)
                    .with_endpoint(
                        FlightEndpoint::new().with_ticket(Ticket::new(ticket_json.into_bytes())),
                    ))
            })
            .collect();

        Ok(Response::new(Box::pin(futures_util::stream::iter(infos))))
    }

    pub(super) async fn get_flight_info_impl(
        &self,
        request: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<FlightInfo>, Status> {
        let principal = self
            .auth
            .authenticate_business(&request, ApiPermissions::READ)?;
        let desc = request.into_inner();
        let ticket_bytes = if !desc.cmd.is_empty() {
            desc.cmd.to_vec()
        } else if let Some(name) = desc.path.first() {
            serde_json::to_vec(&serde_json::json!({
                "graph": name,
                "op": "degrees",
            }))
            .map_err(|e| Status::internal(e.to_string()))?
        } else {
            return Err(Status::invalid_argument(
                "FlightDescriptor must specify cmd JSON ticket or graph path",
            ));
        };

        let mut parsed: QueryTicket = serde_json::from_slice(&ticket_bytes)
            .map_err(|e| Status::invalid_argument(format!("invalid query ticket JSON: {}", e)))?;
        if !principal.allows_space(&parsed.graph) {
            return Err(Status::permission_denied(format!(
                "principal '{}' is not authorized to access space '{}'",
                principal.principal_id, parsed.graph
            )));
        }
        let snapshot = parsed.op == "sbm_snapshot";
        if snapshot {
            sbm::check_ticket(&ticket_bytes)?;
        }
        let statistics = statistics::Request::take(&mut parsed)?;
        let info_meta = self
            .space_mgr
            .space_info(&parsed.graph)
            .map_err(|_| Status::not_found(format!("space '{}' is not mounted", parsed.graph)))?;

        let info = FlightInfo::new()
            .with_descriptor(desc)
            .with_total_records(if snapshot {
                1
            } else if statistics.is_some() {
                -1
            } else {
                info_meta.num_nodes as i64
            })
            .with_endpoint(FlightEndpoint::new().with_ticket(Ticket::new(ticket_bytes)));
        Ok(Response::new(info))
    }

    pub(super) async fn poll_flight_info_impl(
        &self,
        request: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<PollInfo>, Status> {
        let _ = self
            .auth
            .authenticate_business(&request, ApiPermissions::READ)?;
        Err(Status::unimplemented("poll_flight_info is not used"))
    }

    pub(super) async fn get_schema_impl(
        &self,
        request: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<SchemaResult>, Status> {
        let _ = self
            .auth
            .authenticate_business(&request, ApiPermissions::READ)?;
        Err(Status::unimplemented("use DoGet or GetFlightInfo"))
    }

    pub(super) async fn do_get_impl(
        &self,
        request: Request<Ticket>,
    ) -> std::result::Result<Response<BoxFlightStream<FlightData>>, Status> {
        let principal = self
            .auth
            .authenticate_business(&request, ApiPermissions::READ)?;
        let ticket = request.into_inner();
        let parsed: QueryTicket = serde_json::from_slice(&ticket.ticket)
            .map_err(|e| Status::invalid_argument(format!("invalid Ticket JSON: {}", e)))?;
        if !principal.allows_space(&parsed.graph) {
            return Err(Status::permission_denied(format!(
                "principal '{}' is not authorized to access space '{}'",
                principal.principal_id, parsed.graph
            )));
        }

        let svc = self.clone();
        let counters = (parsed.op == "sbm_snapshot").then(|| Arc::clone(&self.flight_counters.sbm));
        let batch = if let Some(stats) = &counters {
            sbm::check_ticket(&ticket.ticket)?;
            stats.receive(&ticket);
            sbm::describe(svc, parsed.graph, parsed.min_required_seq).await?
        } else {
            tokio::task::spawn_blocking(move || execute_query_batch(&svc.ctx, parsed))
                .await
                .map_err(|e| Status::internal(format!("query worker panicked: {}", e)))??
        };

        let schema = batch.schema();
        let flight_stream = FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .build(futures_util::stream::once(async move { Ok(batch) }))
            .inspect_ok(move |frame| {
                if let Some(stats) = &counters {
                    stats.send(frame);
                }
            })
            .map_err(|e| Status::internal(format!("Arrow Flight encoding error: {}", e)));

        Ok(Response::new(Box::pin(flight_stream)))
    }
}
