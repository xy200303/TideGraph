//! Persistent, single-request-per-stream worker RPC client.
use super::*;
use arrow_flight::flight_service_client::FlightServiceClient;
use std::sync::Mutex;
use std::time::Duration;

use tokio::sync::mpsc as tokio_mpsc;
use tonic::metadata::MetadataValue;
use tonic::transport::{Channel, Endpoint};

#[cfg(test)]
mod tests;

#[derive(Clone)]
struct RequestFrames {
    body: Bytes,
    headers: Option<(Bytes, Bytes)>,
}

type StreamRpcCmd = (u32, u64, RequestFrames, std_mpsc::SyncSender<Result<Bytes>>);

struct FlightPeerStream {
    cmd_tx: tokio_mpsc::Sender<StreamRpcCmd>,
    control_timeout: Duration,
    // The caller owns the task lifetime, including a stalled handshake or
    // response. Dropping this sender cancels the entire exchange so a late
    // frame can never satisfy a subsequent command on a pooled stream.
    _stop: oneshot::Sender<()>,
}

fn control_timeout(value: std::result::Result<String, std::env::VarError>) -> Result<Duration> {
    let timeout_ms = match value {
        Err(std::env::VarError::NotPresent) => Some(15_000),
        Ok(s) => s.trim().parse::<u64>().ok().filter(|&v| v > 0),
        Err(_) => None,
    };
    timeout_ms.map(Duration::from_millis).ok_or_else(|| {
        Error::InvalidArgument(
            "TIDEGRAPH_WORKER_CONTROL_TIMEOUT_MS must be a positive integer".into(),
        )
    })
}

fn unavailable(stage: &str, timeout: Duration) -> Error {
    Error::BackendNotAvailable {
        backend: "flight".into(),
        reason: format!("worker {stage} timed out after {} ms", timeout.as_millis()),
    }
}

fn decode_error_status(addr: &str, status: u32, resp: &[u8]) -> Error {
    let msg = String::from_utf8_lossy(resp).into_owned();
    match status {
        RESP_ERR_BACKEND_UNAVAILABLE => {
            let (backend, reason) = msg
                .split_once('\n')
                .map(|(b, r)| (b.to_string(), r.to_string()))
                .unwrap_or_else(|| ("gpu".to_string(), msg));
            Error::BackendNotAvailable {
                backend,
                reason: format!("worker '{}': {}", addr, reason),
            }
        }
        RESP_ERR_BACKEND_UNSUPPORTED => {
            let mut parts = msg.splitn(3, '\n');
            let backend = parts.next().unwrap_or("gpu").to_string();
            let algorithm = parts.next().unwrap_or("unknown").to_string();
            let reason = parts.next().unwrap_or(&msg).to_string();
            Error::BackendUnsupported {
                backend,
                algorithm,
                reason: format!("worker '{}': {}", addr, reason),
            }
        }
        RESP_ERR_INVALID_ARG => Error::InvalidArgument(format!("worker '{}': {}", addr, msg)),
        _ => Error::Runtime(format!("worker '{}' error: {}", addr, msg)),
    }
}

/// Persistent per-peer `Apache Arrow Flight` `DoExchange` connection pool.
pub(crate) struct PeerConnectionPool {
    peers: Vec<String>,
    idle_streams: Vec<Mutex<Vec<FlightPeerStream>>>,
    auth_token: Option<String>,
    control_timeout: Duration,
    rt: Option<tokio::runtime::Runtime>,
}

impl Drop for PeerConnectionPool {
    fn drop(&mut self) {
        for slot in &self.idle_streams {
            if let Ok(mut guard) = slot.lock() {
                guard.clear();
            }
        }
        if let Some(rt) = self.rt.take() {
            rt.shutdown_background();
        }
    }
}

impl PeerConnectionPool {
    pub fn new(peers: Vec<String>, auth_token: Option<String>) -> Result<Self> {
        for peer in &peers {
            if crate::normalize_peer_addr(peer)? != peer {
                return Err(Error::InvalidArgument(
                    "worker pool requires normalized host:port".into(),
                ));
            }
        }
        let control_timeout =
            control_timeout(std::env::var("TIDEGRAPH_WORKER_CONTROL_TIMEOUT_MS"))?;
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|e| {
                Error::Runtime(format!("Flight worker pool runtime init failed: {}", e))
            })?;
        let mut idle_streams = Vec::with_capacity(peers.len());
        for _ in 0..peers.len() {
            idle_streams.push(Mutex::new(Vec::new()));
        }
        Ok(Self {
            peers,
            idle_streams,
            auth_token: auth_token.filter(|s| !s.is_empty()),
            control_timeout,
            rt: Some(rt),
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.peers.len()
    }

    #[inline]
    pub fn peers(&self) -> &[String] {
        &self.peers
    }

    fn open_peer_stream(&self, peer_idx: usize) -> Result<FlightPeerStream> {
        let addr = self.peers[peer_idx].clone();
        let token = self.auth_token.clone();
        let Some(ref rt) = self.rt else {
            return Err(Error::Internal("Flight exchange runtime shut down".into()));
        };

        let (ready_tx, ready_rx) = std_mpsc::sync_channel::<Result<()>>(1);
        let (cmd_tx, mut cmd_rx) = tokio_mpsc::channel::<StreamRpcCmd>(1);

        let (stop, cancelled) = oneshot::channel::<()>();
        let exchange = async move {
            let uri = format!("http://{}", addr);
            let ep = match Endpoint::from_shared(uri) {
                Ok(e) => e.tcp_nodelay(true),
                Err(e) => {
                    let _ = ready_tx.send(Err(Error::InvalidArgument(format!(
                        "invalid Flight worker endpoint '{}': {}",
                        addr, e
                    ))));
                    return;
                }
            };
            let channel: Channel = match ep.connect().await {
                Ok(c) => c,
                Err(e) => {
                    let _ = ready_tx.send(Err(Error::Runtime(format!(
                        "connect Flight worker '{}' failed: {}",
                        addr, e
                    ))));
                    return;
                }
            };
            let mut client = FlightServiceClient::new(channel)
                .max_decoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES)
                .max_encoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES);

            let (out_tx, out_rx) = tokio_mpsc::channel::<FlightData>(1);
            let outbound_stream = async_stream_from_rx(out_rx);
            let mut req = Request::new(outbound_stream);
            if let Some(ref tok) = token {
                let Ok(v) = MetadataValue::try_from(format!("Bearer {}", tok)) else {
                    let _ = ready_tx.send(Err(Error::InvalidArgument(
                        "invalid worker authorization metadata".into(),
                    )));
                    return;
                };
                req.metadata_mut().insert("authorization", v);
            }

            //Note: Tonic begins `do_exchange` as soon as headers are exchanged or first frame arrives;
            // push an initial descriptor frame or await `do_exchange` concurrently with `cmd_rx`!
            let mut inbound: Streaming<FlightData> = match client.do_exchange(req).await {
                Ok(resp) => resp.into_inner(),
                Err(status) => {
                    let _ = ready_tx.send(Err(Error::Runtime(format!(
                        "Flight worker '{}' rejected DoExchange: {}",
                        addr,
                        status.message()
                    ))));
                    return;
                }
            };

            let _ = ready_tx.send(Ok(()));
            let mut first_frame = true;

            while let Some((op_code, job_id, payload, reply_tx)) = cmd_rx.recv().await {
                let meta = encode_exchange_meta(op_code, job_id);
                let mut descriptor = if first_frame {
                    first_frame = false;
                    Some(FlightDescriptor::new_cmd(WORKER_EXCHANGE_CMD.to_vec()))
                } else {
                    None
                };
                let data_header = if let Some((schema, record)) = payload.headers {
                    let frame = FlightData {
                        flight_descriptor: descriptor.take(),
                        app_metadata: Bytes::copy_from_slice(&meta),
                        data_header: schema,
                        ..Default::default()
                    };
                    if out_tx.send(frame).await.is_err() {
                        let _ =
                            reply_tx.send(Err(Error::Io(std::io::ErrorKind::BrokenPipe.into())));
                        break;
                    }
                    record
                } else {
                    Bytes::new()
                };
                let frame = FlightData {
                    flight_descriptor: descriptor,
                    data_header,
                    app_metadata: Bytes::copy_from_slice(&meta),
                    data_body: payload.body,
                };
                if out_tx.send(frame).await.is_err() {
                    let _ = reply_tx.send(Err(Error::Io(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "Flight outbound stream closed",
                    ))));
                    break;
                }
                match inbound.message().await {
                    Ok(Some(resp_frame)) => {
                        if !resp_frame.data_header.is_empty()
                            || resp_frame.flight_descriptor.is_some()
                        {
                            let _ = reply_tx.send(Err(Error::InvalidArgument(
                                "unexpected worker response header".into(),
                            )));
                            break;
                        }
                        match decode_exchange_meta(&resp_frame.app_metadata) {
                            Ok((_, received)) if received != job_id => {
                                let _ = reply_tx.send(Err(Error::Runtime(
                                    "mismatched Flight response job".into(),
                                )));
                                break;
                            }
                            Ok((status, _)) => {
                                let answer =
                                    Payload::admit(resp_frame.data_body).and_then(|data| {
                                        let bytes = data.into_bytes();
                                        if status == RESP_OK {
                                            Ok(bytes)
                                        } else {
                                            Err(decode_error_status(&addr, status, &bytes))
                                        }
                                    });
                                let _ = reply_tx.send(answer);
                            }
                            Err(e) => {
                                let _ = reply_tx.send(Err(e));
                                break;
                            }
                        }
                    }
                    Ok(None) => {
                        let _ = reply_tx.send(Err(Error::Io(std::io::Error::new(
                            std::io::ErrorKind::UnexpectedEof,
                            "Flight peer closed DoExchange stream",
                        ))));
                        break;
                    }
                    Err(status) => {
                        if status.code() == tonic::Code::ResourceExhausted {
                            let _ =
                                reply_tx.send(Err(exchange::peer_refusal(&addr, status.message())));
                        } else if status.code() == tonic::Code::InvalidArgument {
                            let _ =
                                reply_tx.send(Err(Error::InvalidArgument(status.message().into())));
                        } else if status.code() == tonic::Code::Unauthenticated {
                            let _ = reply_tx.send(Err(Error::Runtime(format!(
                                "worker '{}' authentication rejected: {}",
                                addr,
                                status.message()
                            ))));
                        } else {
                            let _ = reply_tx.send(Err(Error::Io(std::io::Error::other(format!(
                                "Flight stream error from '{}': {}",
                                addr, status
                            )))));
                        }
                        break;
                    }
                }
            }
        };
        rt.spawn(async move {
            tokio::select! {
                _ = cancelled => {},
                _ = exchange => {},
            }
        });
        let stream = FlightPeerStream {
            cmd_tx,
            control_timeout: self.control_timeout,
            _stop: stop,
        };
        match ready_rx.recv_timeout(self.control_timeout) {
            Ok(Ok(())) => Ok(stream),
            Ok(Err(e)) => Err(e),
            Err(std_mpsc::RecvTimeoutError::Timeout) => {
                Err(unavailable("connection", self.control_timeout))
            }
            Err(std_mpsc::RecvTimeoutError::Disconnected) => Err(Error::Runtime(
                "Flight peer stream task terminated during connect".into(),
            )),
        }
    }

    fn roundtrip_on_stream(
        stream: &FlightPeerStream,
        op_code: u32,
        job_id: u64,
        payload: RequestFrames,
        tx_counter: &AtomicU64,
        rx_counter: &AtomicU64,
        msg_counter: &AtomicU64,
    ) -> Result<Bytes> {
        let (reply_tx, reply_rx) = std_mpsc::sync_channel::<Result<Bytes>>(1);
        let (extra, count) = payload
            .headers
            .as_ref()
            .map_or((0, 1), |(s, r)| (12 + s.len() + r.len(), 2));
        let wire_tx = (12 + payload.body.len() + extra) as u64;
        stream
            .cmd_tx
            .try_send((op_code, job_id, payload, reply_tx))
            .map_err(|_| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "Flight peer command channel closed",
                ))
            })?;
        tx_counter.fetch_add(wire_tx, Ordering::Relaxed);
        msg_counter.fetch_add(count, Ordering::Relaxed);

        let disconnected = || {
            Error::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "Flight peer reply channel dropped",
            ))
        };
        // A long kernel or a large write is not a liveness probe. Never
        // replay an operation merely because its control deadline elapsed.
        let res = if matches!(op_code, OP_PING | OP_RELEASE_JOB) {
            reply_rx
                .recv_timeout(stream.control_timeout)
                .map_err(|e| match e {
                    std_mpsc::RecvTimeoutError::Timeout => unavailable(
                        if op_code == OP_PING {
                            "probe"
                        } else {
                            "release"
                        },
                        stream.control_timeout,
                    ),
                    std_mpsc::RecvTimeoutError::Disconnected => disconnected(),
                })??
        } else {
            reply_rx.recv().map_err(|_| disconnected())??
        };
        rx_counter.fetch_add((12 + res.len()) as u64, Ordering::Relaxed);
        Ok(res)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn call(
        &self,
        peer_idx: usize,
        op_code: u32,
        job_id: u64,
        payload: Bytes,
        tx_counter: &AtomicU64,
        rx_counter: &AtomicU64,
        msg_counter: &AtomicU64,
    ) -> Result<Bytes> {
        let body = Payload::admit(payload)?;
        self.call_prepared(
            peer_idx,
            op_code,
            job_id,
            body,
            tx_counter,
            rx_counter,
            msg_counter,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn call_prepared(
        &self,
        peer_idx: usize,
        op_code: u32,
        job_id: u64,
        body: Payload,
        tx_counter: &AtomicU64,
        rx_counter: &AtomicU64,
        msg_counter: &AtomicU64,
    ) -> Result<Bytes> {
        let payload = RequestFrames {
            body: body.into_bytes(),
            headers: None,
        };
        if peer_idx >= self.peers.len() {
            return Err(Error::InvalidArgument("invalid Flight peer".into()));
        }
        let pooled = self
            .idle_streams
            .get(peer_idx)
            .and_then(|m| m.lock().ok().and_then(|mut v| v.pop()));

        if let Some(stream) = pooled {
            match Self::roundtrip_on_stream(
                &stream,
                op_code,
                job_id,
                payload.clone(),
                tx_counter,
                rx_counter,
                msg_counter,
            ) {
                Ok(resp) => {
                    if let Ok(mut guard) = self.idle_streams[peer_idx].lock() {
                        guard.push(stream);
                    }
                    return Ok(resp);
                }
                Err(Error::Io(_)) => {
                    // Pooled HTTP/2 stream dropped; reconnect once below.
                }
                Err(other) => return Err(other),
            }
        }

        let fresh = self.open_peer_stream(peer_idx)?;
        let resp = Self::roundtrip_on_stream(
            &fresh,
            op_code,
            job_id,
            payload,
            tx_counter,
            rx_counter,
            msg_counter,
        )?;
        if let Ok(mut guard) = self.idle_streams[peer_idx].lock() {
            guard.push(fresh);
        }
        Ok(resp)
    }

    /// Two Flight frames per page. Only one page is in flight per worker.
    pub fn install_shard(
        &self,
        peer: usize,
        job: u64,
        shard: GraphPartitionShard,
        tx: &AtomicU64,
        rx: &AtomicU64,
        messages: &AtomicU64,
    ) -> Result<()> {
        if peer >= self.peers.len() || shard.rank != peer {
            return Err(Error::InvalidArgument("wrong partition owner".into()));
        }
        let pages = partition::Pages::new(job, shard)?;
        // A disconnected exchange loses its private assembly. Replay once
        // from immutable Arrow columns. An identical final commit is idempotent.
        let send = || -> Result<()> {
            let stream = self.open_peer_stream(peer)?;
            for index in 0..pages.len() {
                let (schema, record) = pages.encode(index)?;
                let frames = RequestFrames {
                    body: record.data_body,
                    headers: Some((schema.data_header, record.data_header)),
                };
                let ack = Self::roundtrip_on_stream(
                    &stream,
                    OP_INSTALL_SHARD,
                    job,
                    frames,
                    tx,
                    rx,
                    messages,
                )?;
                if !ack.is_empty() {
                    return Err(Error::InvalidArgument(
                        "unexpected partition response".into(),
                    ));
                }
            }
            Ok(())
        };
        match send() {
            Err(Error::Io(_)) => send()?,
            result => result?,
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn flight_queue_preserves_both_payload_allocations() -> Result<()> {
    let (cmd_tx, mut rx) = tokio_mpsc::channel::<StreamRpcCmd>(1);
    let stream = FlightPeerStream {
        cmd_tx,
        control_timeout: Duration::from_secs(2),
        _stop: oneshot::channel().0,
    };
    let request = vec![0x5a_u8; 128 << 10];
    let response = vec![0xa5_u8; 64 << 10];
    let request_id = request.as_ptr() as usize;
    let response_id = response.as_ptr() as usize;
    let (tx, received, calls) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    std::thread::scope(|s| -> Result<()> {
        let peer = s.spawn(move || {
            let (op, job, body, reply) = rx
                .blocking_recv()
                .ok_or_else(|| Error::Internal("missing request".into()))?;
            assert_eq!((op, job), (OP_TOP_K_INSTALL, 37));
            assert_eq!(body.body.as_ptr() as usize, request_id);
            reply
                .send(Ok(Bytes::from(response)))
                .map_err(|_| Error::Internal("missing receiver".into()))
        });
        let shared = Bytes::from(request);
        let data = PeerConnectionPool::roundtrip_on_stream(
            &stream,
            OP_TOP_K_INSTALL,
            37,
            RequestFrames {
                body: shared.clone(),
                headers: None,
            },
            &tx,
            &received,
            &calls,
        )?;
        assert_eq!(data.as_ptr() as usize, response_id);
        assert_eq!(shared.as_ptr() as usize, request_id);
        assert_eq!(tx.load(Ordering::Relaxed), (128 << 10) + 12);
        assert_eq!(received.load(Ordering::Relaxed), (64 << 10) + 12);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        peer.join()
            .map_err(|_| Error::Internal("mock worker failed".into()))?
    })
}

fn async_stream_from_rx(
    owned_rx: tokio_mpsc::Receiver<FlightData>,
) -> impl Stream<Item = FlightData> + Send + 'static {
    futures_util::stream::unfold(owned_rx, |mut r| async move {
        let item = r.recv().await?;
        Some((item, r))
    })
}
