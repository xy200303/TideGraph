//! Programmable edge-construction and message-passing kernel IR, feature tables, validator, and stack VM.

mod columns;
mod compile;
mod ir;
mod sparse;
mod spec;
pub(crate) mod validate;
mod vm;

/// Maximum number of local `Let` register slots per compiled [`KernelExpr`].
pub const MAX_KERNEL_LOCALS: usize = 16;
/// Fixed evaluation stack capacity per thread (zero heap allocation during evaluation).
pub const MAX_VM_STACK: usize = 48;

pub use columns::{EdgeFeatureTable, NodeFeatureTable};
pub use compile::CompiledExpr;
pub use ir::{BinaryOp, KernelExpr, NodeSide, UnaryOp};
pub use spec::{
    CandidateBlocking, EdgeDirectionMode, EdgeKernelSpec, ImplicitFeatureMap, PropagateDirection,
    PropagateReduceOp, PropagateResult, PropagateSpec,
};
pub use validate::RuleInputs;
pub use vm::EvalContext;
