//! Tonic `NamedService` and `tower::Service` HTTP/2 router for `tidegraph.v1.TideGraphService`.
#![allow(clippy::result_large_err)]

use super::pb;
use super::service::TideGraphGrpcService;
use futures_core::Stream;
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use tonic::body::BoxBody;
use tonic::codec::ProstCodec;
use tonic::server::{Grpc, NamedService, ServerStreamingService, UnaryService};
use tonic::{Request, Response, Status};
use tower::Service;

#[derive(Clone)]
pub struct TideGraphServiceServer {
    inner: TideGraphGrpcService,
    max_decoding_message_size: usize,
    max_encoding_message_size: usize,
}

impl TideGraphServiceServer {
    pub fn new(inner: TideGraphGrpcService) -> Self {
        Self {
            inner,
            max_decoding_message_size: 256 * 1024 * 1024,
            max_encoding_message_size: 256 * 1024 * 1024,
        }
    }

    pub fn max_decoding_message_size(mut self, limit: usize) -> Self {
        self.max_decoding_message_size = limit;
        self
    }

    pub fn max_encoding_message_size(mut self, limit: usize) -> Self {
        self.max_encoding_message_size = limit;
        self
    }
}

impl NamedService for TideGraphServiceServer {
    const NAME: &'static str = "tidegraph.v1.TideGraphService";
}

macro_rules! dispatch_unary {
    ($svc:expr, $max_dec:expr, $max_enc:expr, $req:expr, $req_ty:ty, $resp_ty:ty, $method:ident) => {{
        struct Handler(TideGraphGrpcService);
        impl UnaryService<$req_ty> for Handler {
            type Response = $resp_ty;
            type Future = Pin<Box<dyn Future<Output = Result<Response<$resp_ty>, Status>> + Send>>;
            fn call(&mut self, request: Request<$req_ty>) -> Self::Future {
                let s = self.0.clone();
                Box::pin(async move { s.$method(request).await })
            }
        }
        let mut g = Grpc::new(ProstCodec::<$resp_ty, $req_ty>::default())
            .max_decoding_message_size($max_dec)
            .max_encoding_message_size($max_enc);
        Box::pin(async move { Ok(g.unary(Handler($svc), $req).await) })
    }};
}

impl Service<http::Request<BoxBody>> for TideGraphServiceServer {
    type Response = http::Response<BoxBody>;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: http::Request<BoxBody>) -> Self::Future {
        let inner = self.inner.clone();
        let max_dec = self.max_decoding_message_size;
        let max_enc = self.max_encoding_message_size;

        match req.uri().path() {
            "/tidegraph.v1.TideGraphService/Ping" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::PingRequest,
                    pb::PingResponse,
                    handle_ping
                )
            }
            "/tidegraph.v1.TideGraphService/MountSpace" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::MountSpaceRequest,
                    pb::SpaceInfo,
                    handle_mount_space
                )
            }
            "/tidegraph.v1.TideGraphService/UnmountSpace" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::UnmountSpaceRequest,
                    pb::UnmountSpaceResponse,
                    handle_unmount_space
                )
            }
            "/tidegraph.v1.TideGraphService/GetSpace" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::GetSpaceRequest,
                    pb::SpaceInfo,
                    handle_get_space
                )
            }
            "/tidegraph.v1.TideGraphService/ListSpaces" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::ListSpacesRequest,
                    pb::ListSpacesResponse,
                    handle_list_spaces
                )
            }
            "/tidegraph.v1.TideGraphService/HibernateSpace" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::HibernateSpaceRequest,
                    pb::HibernateSpaceResponse,
                    handle_hibernate_space
                )
            }
            "/tidegraph.v1.TideGraphService/InternSpaceNodes" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::InternSpaceNodesRequest,
                    pb::InternSpaceNodesResponse,
                    handle_intern_space_nodes
                )
            }
            "/tidegraph.v1.TideGraphService/ResolveSpaceNodes" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::ResolveSpaceNodesRequest,
                    pb::ResolveSpaceNodesResponse,
                    handle_resolve_space_nodes
                )
            }
            "/tidegraph.v1.TideGraphService/ApplyDelta" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::ApplyDeltaRequest,
                    pb::SpaceInfo,
                    handle_apply_delta
                )
            }
            "/tidegraph.v1.TideGraphService/SyncSpaceDelta" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::SyncSpaceDeltaRequest,
                    pb::SpaceInfo,
                    handle_sync_space_delta
                )
            }
            "/tidegraph.v1.TideGraphService/CompactSpace" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::CompactSpaceRequest,
                    pb::CompactSpaceResponse,
                    handle_compact_space
                )
            }
            "/tidegraph.v1.TideGraphService/QueryContextSubgraph" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::ContextSubgraphRequest,
                    pb::ContextSubgraphResponse,
                    handle_query_context_subgraph
                )
            }
            "/tidegraph.v1.TideGraphService/QueryCausalSubgraph" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::CausalSubgraphRequest,
                    pb::CausalSubgraphResponse,
                    handle_query_causal_subgraph
                )
            }
            "/tidegraph.v1.TideGraphService/CreateToken" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::CreateTokenRequest,
                    pb::CreateTokenResponse,
                    handle_create_token
                )
            }
            "/tidegraph.v1.TideGraphService/ListTokens" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::ListTokensRequest,
                    pb::ListTokensResponse,
                    handle_list_tokens
                )
            }
            "/tidegraph.v1.TideGraphService/RevokeToken" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::RevokeTokenRequest,
                    pb::RevokeTokenResponse,
                    handle_revoke_token
                )
            }
            "/tidegraph.v1.TideGraphService/RunPGPipeline" => {
                struct StreamHandler(TideGraphGrpcService);
                impl ServerStreamingService<pb::RunPgPipelineRequest> for StreamHandler {
                    type Response = pb::PipelineProgress;
                    type ResponseStream =
                        Pin<Box<dyn Stream<Item = Result<pb::PipelineProgress, Status>> + Send>>;
                    type Future = Pin<
                        Box<
                            dyn Future<Output = Result<Response<Self::ResponseStream>, Status>>
                                + Send,
                        >,
                    >;
                    fn call(&mut self, request: Request<pb::RunPgPipelineRequest>) -> Self::Future {
                        let s = self.0.clone();
                        Box::pin(async move { s.handle_run_pg_pipeline(request).await })
                    }
                }
                let mut g = Grpc::new(
                    ProstCodec::<pb::PipelineProgress, pb::RunPgPipelineRequest>::default(),
                )
                .max_decoding_message_size(max_dec)
                .max_encoding_message_size(max_enc);
                Box::pin(async move { Ok(g.server_streaming(StreamHandler(inner), req).await) })
            }
            _ => Box::pin(async move {
                let mut resp = http::Response::new(tonic::body::empty_body());
                *resp.status_mut() = http::StatusCode::OK;
                resp.headers_mut().insert(
                    http::header::CONTENT_TYPE,
                    http::HeaderValue::from_static("application/grpc"),
                );
                resp.headers_mut()
                    .insert("grpc-status", http::HeaderValue::from_static("12"));
                Ok(resp)
            }),
        }
    }
}
