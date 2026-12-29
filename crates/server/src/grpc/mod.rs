//! Strongly-typed Protobuf v3 `tidegraph.v1.TideGraphService` gRPC implementation.

mod delta;
mod dispatch;
mod nodes;
pub mod pb;
mod pipeline;
mod service;
mod spaces;
mod subgraph;
mod tokens;

pub use dispatch::TideGraphServiceServer;
pub use service::TideGraphGrpcService;
