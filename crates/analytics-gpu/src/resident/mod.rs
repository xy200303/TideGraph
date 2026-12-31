//! Resident VRAM CSR/CSC handle, degree-split cooperative shaders, and readback helpers.

mod dispatch;
mod frontier;
mod handle;
pub(crate) mod memory;
mod readback;
mod spmv;

pub use dispatch::HUB_DEGREE_THRESHOLD;
pub(crate) use dispatch::{dispatch_threads_2d, dispatch_workgroups_2d};
pub use handle::GpuCsrHandle;
pub(crate) use handle::WGSL_SV_JUMP_SHADER;
use handle::{FrontierParams, SpmvParams};
pub(crate) use readback::{mapped_f32, normalize_host_l2, read_back_f32, read_back_u32};
