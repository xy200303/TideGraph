//! Pluggable analytics and graph-construction backend contracts.

mod analytics;
mod kernel;
mod support;

pub use analytics::{
    AnalyticsOp, AnalyticsPlugin, GraphEntry, GraphKernel, ImplicitPprEntry,
    unsupported_analytics_op,
};
pub use kernel::{KernelOp, KernelPlugin, unsupported_kernel_op};
pub use support::{BackendTier, OpPrecision, Support};
