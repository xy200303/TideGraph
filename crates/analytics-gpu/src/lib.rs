//! wgpu analytics over resident and streamed graph views. Only native implementations are registered.

mod compute;
mod neighbors;
pub mod ooc;
mod plugin;
pub mod propagate;
pub mod resident;
mod shard;
mod triangles;

pub use plugin::WgpuAnalyticsPlugin;
pub(crate) use plugin::{CSR_SCOPE, upload_topology};
pub use resident::{GpuCsrHandle, HUB_DEGREE_THRESHOLD};
pub use shard::WgpuShardComputePlugin;
