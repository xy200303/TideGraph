//! HTTP `/readyz`, `/healthz`, and Prometheus `/metrics` Tower layer.

use crate::auth::AuthManager;
use crate::flight::worker_metrics::{self, FlightCounters};
use bytes::Bytes;
use http_body::{Body as HttpBody, Frame as HttpFrame};
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use tg_core::SpaceManager;
use tg_distributed::WorkerState;
use tonic::body::BoxBody;
use tower::{Layer, Service};

struct FixedJsonBody(Option<Bytes>);

impl HttpBody for FixedJsonBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<std::result::Result<HttpFrame<Self::Data>, Self::Error>>> {
        Poll::Ready(self.0.take().map(|b| Ok(HttpFrame::data(b))))
    }

    fn is_end_stream(&self) -> bool {
        self.0.is_none()
    }
}

#[derive(Clone)]
pub(crate) struct HealthProbeLayer {
    pub(crate) engine_name: String,
    pub(crate) space_mgr: Arc<SpaceManager>,
    pub(crate) auth: Arc<AuthManager>,
    pub(crate) worker_state: Arc<WorkerState>,
    pub(crate) flight_counters: Arc<FlightCounters>,
}

impl<S> Layer<S> for HealthProbeLayer {
    type Service = HealthProbeService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        HealthProbeService {
            inner,
            engine_name: self.engine_name.clone(),
            space_mgr: Arc::clone(&self.space_mgr),
            auth: Arc::clone(&self.auth),
            worker_state: Arc::clone(&self.worker_state),
            flight_counters: Arc::clone(&self.flight_counters),
        }
    }
}

#[derive(Clone)]
pub(crate) struct HealthProbeService<S> {
    inner: S,
    engine_name: String,
    space_mgr: Arc<SpaceManager>,
    auth: Arc<AuthManager>,
    worker_state: Arc<WorkerState>,
    flight_counters: Arc<FlightCounters>,
}

fn render_prometheus_metrics(
    engine_name: &str,
    space_mgr: &SpaceManager,
    auth: &AuthManager,
    worker_state: &WorkerState,
    flight_counters: &FlightCounters,
) -> String {
    let spaces = space_mgr.list_spaces().unwrap_or_default();
    let mut resident = 0_usize;
    let mut hibernated = 0_usize;
    let mut disk_scanned = 0_usize;
    let mut total_nodes = 0_u64;
    let mut total_edges = 0_u64;
    let mut resident_bytes = 0_usize;
    for s in &spaces {
        total_nodes = total_nodes.saturating_add(s.num_nodes as u64);
        total_edges = total_edges.saturating_add(s.num_edges as u64);
        resident_bytes = resident_bytes.saturating_add(s.resident_bytes);
        if s.disk_scanned {
            disk_scanned += 1;
        } else if s.hibernated {
            hibernated += 1;
        } else {
            resident += 1;
        }
    }
    let max_bytes = space_mgr.max_resident_bytes().unwrap_or(0);
    let wstats = worker_state.stats();
    let mount = worker_state.mount_stats();
    let partitions = worker_state
        .installed_partitions()
        .map_or(-1, |count| count as i64);
    let resource_metrics = worker_metrics::render(worker_state, flight_counters);
    format!(
        "# HELP tidegraph_info Static daemon version and default compute engine.\n\
         # TYPE tidegraph_info gauge\n\
         tidegraph_info{{version=\"{ver}\",engine=\"{eng}\",auth=\"{auth_mode}\"}} 1\n\
         # HELP tidegraph_spaces_total Number of mounted graph spaces by residency state.\n\
         # TYPE tidegraph_spaces_total gauge\n\
         tidegraph_spaces_total{{state=\"resident\"}} {resident}\n\
         tidegraph_spaces_total{{state=\"hibernated\"}} {hibernated}\n\
         tidegraph_spaces_total{{state=\"disk_scanned\"}} {disk_scanned}\n\
         # HELP tidegraph_resident_memory_bytes Estimated heap bytes occupied by resident CSR spaces.\n\
         # TYPE tidegraph_resident_memory_bytes gauge\n\
         tidegraph_resident_memory_bytes {resident_bytes}\n\
         # HELP tidegraph_max_resident_memory_bytes Configured byte budget before automatic LRU mmap hibernation (0 = unlimited).\n\
         # TYPE tidegraph_max_resident_memory_bytes gauge\n\
         tidegraph_max_resident_memory_bytes {max_bytes}\n\
         # HELP tidegraph_space_nodes_total Total vertices across all mounted spaces.\n\
         # TYPE tidegraph_space_nodes_total gauge\n\
         tidegraph_space_nodes_total {total_nodes}\n\
         # HELP tidegraph_space_edges_total Total edges across all mounted spaces.\n\
         # TYPE tidegraph_space_edges_total gauge\n\
         tidegraph_space_edges_total {total_edges}\n\
         # HELP tidegraph_scoped_tokens_active Number of active scoped tg_... API tokens.\n\
         # TYPE tidegraph_scoped_tokens_active gauge\n\
         tidegraph_scoped_tokens_active {toks}\n\
         # HELP tidegraph_rpc_requests_total Cumulative RPC authorization checks evaluated.\n\
         # TYPE tidegraph_rpc_requests_total counter\n\
         tidegraph_rpc_requests_total {reqs}\n\
         # HELP tidegraph_rpc_auth_denied_total Cumulative unauthenticated or permission-denied RPC rejections.\n\
         # TYPE tidegraph_rpc_auth_denied_total counter\n\
         tidegraph_rpc_auth_denied_total {denied}\n\
         # HELP tidegraph_worker_mount_object_gets_total Object read requests from worker mounts.\n\
         # TYPE tidegraph_worker_mount_object_gets_total counter\n\
         tidegraph_worker_mount_object_gets_total {mount_gets}\n\
         # HELP tidegraph_worker_mount_object_body_bytes_total Completed object bodies including manifests from worker mounts.\n\
         # TYPE tidegraph_worker_mount_object_body_bytes_total counter\n\
         tidegraph_worker_mount_object_body_bytes_total {mount_bodies}\n\
         # HELP tidegraph_worker_mount_chunks_total Decoded CSR chunks consumed by worker mounts including failed jobs.\n\
         # TYPE tidegraph_worker_mount_chunks_total counter\n\
         tidegraph_worker_mount_chunks_total {mount_chunks}\n\
         # HELP tidegraph_worker_mount_decoded_bytes_total Logical bytes of CSR columns consumed by worker mounts.\n\
         # TYPE tidegraph_worker_mount_decoded_bytes_total counter\n\
         tidegraph_worker_mount_decoded_bytes_total {mount_bytes}\n\
         # HELP tidegraph_worker_installed_partitions Published worker partitions (-1 when unavailable).\n\
         # TYPE tidegraph_worker_installed_partitions gauge\n\
         tidegraph_worker_installed_partitions {partitions}\n\
         {resource_metrics}# HELP tidegraph_worker_tx_bytes_total Cumulative distributed worker DoExchange bytes sent.\n\
         # TYPE tidegraph_worker_tx_bytes_total counter\n\
         tidegraph_worker_tx_bytes_total {tx}\n\
         # HELP tidegraph_worker_rx_bytes_total Cumulative distributed worker DoExchange bytes received.\n\
         # TYPE tidegraph_worker_rx_bytes_total counter\n\
         tidegraph_worker_rx_bytes_total {rx}\n\
         # HELP tidegraph_worker_messages_total Cumulative distributed worker DoExchange frames handled.\n\
         # TYPE tidegraph_worker_messages_total counter\n\
         tidegraph_worker_messages_total {msgs}\n",
        ver = env!("CARGO_PKG_VERSION"),
        eng = engine_name,
        auth_mode = auth.mode_summary(),
        toks = auth.num_scoped_tokens(),
        reqs = auth.rpc_requests_total(),
        denied = auth.rpc_auth_denied_total(),
        mount_gets = mount.object_gets,
        mount_bodies = mount.object_body_bytes,
        mount_chunks = mount.chunks,
        mount_bytes = mount.decoded_bytes,
        tx = wstats.tx_bytes,
        rx = wstats.rx_bytes,
        msgs = wstats.messages_sent,
    )
}

impl<S, ReqBody> Service<http::Request<ReqBody>> for HealthProbeService<S>
where
    S: Service<http::Request<ReqBody>, Response = http::Response<BoxBody>> + Clone + Send + 'static,
    S::Future: Send + 'static,
    ReqBody: Send + 'static,
{
    type Response = http::Response<BoxBody>;
    type Error = S::Error;
    type Future =
        Pin<Box<dyn Future<Output = std::result::Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<std::result::Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, req: http::Request<ReqBody>) -> Self::Future {
        let path = req.uri().path();
        if path == "/readyz" || path == "/healthz" {
            let space_count = self.space_mgr.list_spaces().map(|v| v.len()).unwrap_or(0);
            let body_json = format!(
                "{{\"status\":\"ok\",\"service\":\"tidegraphd\",\"version\":\"{}\",\"engine\":\"{}\",\"auth\":\"{}\",\"spaces\":{}}}",
                env!("CARGO_PKG_VERSION"),
                self.engine_name,
                self.auth.mode_summary(),
                space_count,
            );
            let boxed =
                tonic::body::boxed(FixedJsonBody(Some(Bytes::from(body_json.into_bytes()))));
            let mut resp = http::Response::new(boxed);
            *resp.status_mut() = http::StatusCode::OK;
            resp.headers_mut().insert(
                http::header::CONTENT_TYPE,
                http::HeaderValue::from_static("application/json"),
            );
            return Box::pin(async move { Ok(resp) });
        }
        if path == "/metrics" {
            let body_txt = render_prometheus_metrics(
                &self.engine_name,
                &self.space_mgr,
                &self.auth,
                &self.worker_state,
                &self.flight_counters,
            );
            let boxed = tonic::body::boxed(FixedJsonBody(Some(Bytes::from(body_txt.into_bytes()))));
            let mut resp = http::Response::new(boxed);
            *resp.status_mut() = http::StatusCode::OK;
            resp.headers_mut().insert(
                http::header::CONTENT_TYPE,
                http::HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
            );
            return Box::pin(async move { Ok(resp) });
        }
        let fut = self.inner.call(req);
        Box::pin(fut)
    }
}
