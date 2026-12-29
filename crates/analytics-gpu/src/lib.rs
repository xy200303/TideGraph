//! wgpu analytics over resident and streamed graph views. Only native implementations are registered.

mod compute;
pub mod gpu_analytics;
pub mod gpu_propagate;
mod neighbors;
pub mod ooc_gpu;
mod plugin;
mod shard;
mod triangles;

pub use gpu_analytics::{GpuCsrHandle, HUB_DEGREE_THRESHOLD};
pub use plugin::WgpuAnalyticsPlugin;
pub(crate) use plugin::{CSR_SCOPE, upload_topology};
pub use shard::WgpuShardComputePlugin;
