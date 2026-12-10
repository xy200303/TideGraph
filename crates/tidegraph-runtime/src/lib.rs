//! `tidegraph-runtime`: Ping-Pong double-buffered out-of-core scheduler,
//! Arrow Flight unidirectional ring service, `governor` token-bucket bandwidth limiter,
//! and atomic tile checkpointing.

pub mod checkpoint;
pub mod flight_ring;
pub mod rate_limiter;
pub mod scheduler;

pub use checkpoint::CheckpointManifest;
pub use flight_ring::{pull_ring_shard_flight, RingFlightService};
pub use rate_limiter::TokenBucketLimiter;
pub use scheduler::{ClusterMode, Context, ContextConfig, JaccardBuildOptions};
