//! Authenticated Worker DoExchange data path, shared by embedded workers
//! and tidegraphd. Polling the response drives intake. A slow consumer cannot
//! fill another per-stream task queue while it is holding a reply.
use super::*;
use futures_util::StreamExt;
use tg_core::Resource;

#[derive(serde::Serialize, serde::Deserialize)]
struct Refusal {
    resource: Resource,
    requested_bytes: usize,
    available_bytes: Option<usize>,
}

fn rpc_error(error: Error) -> Status {
    match error {
        Error::BudgetExceeded {
            resource,
            requested_bytes,
            available_bytes,
            ..
        } => {
            let refusal = Refusal {
                resource,
                requested_bytes,
                available_bytes,
            };
            match serde_json::to_string(&refusal) {
                Ok(message) => Status::resource_exhausted(message),
                Err(e) => Status::internal(e.to_string()),
            }
        }
        Error::InvalidArgument(reason) => Status::invalid_argument(reason),
        other => Status::internal(other.to_string()),
    }
}

pub(super) fn peer_refusal(address: &str, message: &str) -> Error {
    match serde_json::from_str::<Refusal>(message) {
        Ok(details) => Error::BudgetExceeded {
            worker: address.to_owned(),
            resource: details.resource,
            available_bytes: details.available_bytes,
            requested_bytes: details.requested_bytes,
        },
        Err(_) => Error::Runtime(format!("worker '{address}' resource exhausted: {message}")),
    }
}

/// Serve the worker exchange after the service has authorized the join token.
/// No detached producer reads the next frame while the consumer is paused.
pub fn worker_exchange(
    state: Arc<WorkerState>,
    inbound: impl Stream<Item = std::result::Result<FlightData, Status>> + Unpin + Send + 'static,
) -> BoxFlightStream<FlightData> {
    Box::pin(futures_util::stream::unfold(
        Some((state, inbound, true, None)),
        |cursor| async move {
            let (state, mut inbound, first, mut pending) = cursor?;
            let frame = match inbound.next().await? {
                Ok(frame) => frame,
                Err(status) => return Some((Err(status), None)),
            };
            let dedicated = !frame.data_header.is_empty();
            let result = handle(&state, frame, first, &mut pending, &mut inbound).await;
            let next = (result.is_ok() && (!dedicated || pending.is_some()))
                .then_some((state, inbound, false, pending));
            Some((result, next))
        },
    ))
}

async fn handle(
    state: &Arc<WorkerState>,
    frame: FlightData,
    first: bool,
    pending: &mut Option<partition::Assembly>,
    inbound: &mut (impl Stream<Item = std::result::Result<FlightData, Status>> + Unpin),
) -> std::result::Result<FlightData, Status> {
    let expected = first.then(|| FlightDescriptor::new_cmd(WORKER_EXCHANGE_CMD.to_vec()));
    if frame.flight_descriptor != expected {
        return Err(Status::invalid_argument("unexpected worker descriptor"));
    }
    let (op, job) = decode_exchange_meta(&frame.app_metadata).map_err(rpc_error)?;
    if pending.is_some() && op != OP_INSTALL_SHARD {
        return Err(Status::invalid_argument("expected partition continuation"));
    }
    if op == OP_INSTALL_SHARD {
        if (!first && pending.is_none()) || !frame.data_body.is_empty() {
            return Err(Status::invalid_argument("unexpected partition schema body"));
        }
        let schema = partition::admit_header(frame.data_header).map_err(rpc_error)?;
        let record = inbound
            .next()
            .await
            .ok_or_else(|| Status::invalid_argument("missing partition record"))??;
        if record.app_metadata != frame.app_metadata || record.flight_descriptor.is_some() {
            return Err(Status::invalid_argument("wrong partition record envelope"));
        }
        let header = partition::admit_header(record.data_header).map_err(rpc_error)?;
        let body = Payload::admit(record.data_body)
            .map_err(rpc_error)?
            .into_bytes();
        let received = 24 + schema.len() + header.len() + body.len();
        state.rx_bytes.fetch_add(received as u64, Ordering::Relaxed);
        state.messages_handled.fetch_add(2, Ordering::Relaxed);
        let mut partial = pending.take();
        let (next, prepared) = tokio::task::spawn_blocking(move || {
            let prepared = partition::prepare(&mut partial, job, schema, header, body)?;
            Ok::<_, Error>((partial, prepared))
        })
        .await
        .map_err(|e| Status::internal(format!("partition task failed: {e}")))?
        .map_err(rpc_error)?;
        *pending = next;
        partition::publish(state, job, prepared).map_err(rpc_error)?;
        state.tx_bytes.fetch_add(12, Ordering::Relaxed);
        return Ok(FlightData {
            app_metadata: Bytes::copy_from_slice(&encode_exchange_meta(RESP_OK, job)),
            ..Default::default()
        });
    }
    if !frame.data_header.is_empty() {
        return Err(Status::invalid_argument("unexpected worker data header"));
    }
    // Admit immediately after Tonic decoding, before entering the blocking pool.
    // On cancellation a running kernel retains its input until it returns.
    let payload = Payload::admit(frame.data_body).map_err(rpc_error)?;
    let response = if op == OP_MOUNT {
        let worker = Arc::clone(state);
        let prepared = tokio::task::spawn_blocking(move || worker.prepare_mount(job, payload))
            .await
            .map_err(|e| Status::internal(format!("worker mount failed: {e}")))?;
        state.finish_mount(job, prepared)
    } else if op == OP_PING {
        state.dispatch_admitted(op, job, payload)
    } else {
        let worker = Arc::clone(state);
        tokio::task::spawn_blocking(move || worker.dispatch_admitted(op, job, payload))
            .await
            .map_err(|e| Status::internal(format!("worker task failed: {e}")))?
    };
    let (status, data_body) = response.map_err(rpc_error)?;
    Ok(FlightData {
        flight_descriptor: None,
        data_header: Bytes::new(),
        app_metadata: Bytes::copy_from_slice(&encode_exchange_meta(status, job)),
        data_body,
    })
}
