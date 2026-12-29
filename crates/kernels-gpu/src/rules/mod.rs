//! GPU column packing and WGSL expression code generation for programmable rules.

mod emit;
mod pack;

pub use emit::{WGSL_KERNEL_PREAMBLE, WgslTargetKind, emit_wgsl_expr_block};
pub use pack::PackedGpuNodeColumns;
