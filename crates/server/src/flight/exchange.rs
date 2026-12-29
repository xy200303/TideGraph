//! `DoExchange` router separating business `sbm_fit` streams from worker mesh supersteps.
#![allow(clippy::result_large_err)]

use super::{BoxFlightStream, TideGraphFlightService, sbm};
use crate::auth::ApiPermissions;
use arrow_flight::FlightData;
use futures_util::TryStreamExt;
use std::sync::Arc;
use tonic::{Request, Response, Status, Streaming};

impl TideGraphFlightService {
    pub(super) async fn handle_do_exchange(
        &self,
        request: Request<Streaming<FlightData>>,
    ) -> std::result::Result<Response<BoxFlightStream<FlightData>>, Status> {
        // Business and worker streams never share credentials or a decoder.
        // Do not wait for an input frame before the worker handshake.
        if let Some(operation) = request.metadata().get("x-tidegraph-operation") {
            let principal = self
                .auth
                .authenticate_business(&request, ApiPermissions::READ)?;
            if operation.as_bytes() != b"sbm_fit" {
                return Err(Status::invalid_argument("unknown business exchange"));
            }
            let exchange = sbm::exchange(self.clone(), principal, request.into_inner());
            let counters = Arc::clone(&self.flight_counters.sbm);
            return Ok(Response::new(Box::pin(
                futures_util::stream::once(exchange)
                    .try_flatten()
                    .inspect_ok(move |frame| counters.send(frame)),
            )));
        }
        self.auth.authorize_worker_exchange(&request)?;
        Ok(Response::new(tg_distributed::protocol::worker_exchange(
            Arc::clone(&self.worker_state),
            request.into_inner(),
        )))
    }
}
