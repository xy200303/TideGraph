//! Programmable message passing (`PropagateSpec`) over resident, streamed, and sharded GPUs.

mod layout;
mod ooc;
mod pipeline;
mod resident;
mod stream;

use layout::OocChunkEdgeParams;
pub(crate) use layout::{PropagateGpuParams, PropagatePipelines, pack_adj_and_hubs, state_l1_diff};
pub use ooc::propagate_ooc_gpu_wgpu;
pub(crate) use pipeline::get_or_compile_propagate_pipelines;
pub use resident::propagate_in_memory_gpu_wgpu;
pub(crate) use resident::run_propagate_step_on_buffers;
