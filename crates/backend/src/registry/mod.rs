//! Open [`Engine`] selector, 4-level policy router, and dynamic [`BackendRegistry`].

use crate::plugin::{AnalyticsPlugin, BackendTier, KernelPlugin};
use crate::shard::ShardComputePlugin;

mod implementation;
mod lifecycle;
mod operator;
mod registration;
#[cfg(test)]
mod tests;
mod validation;

pub use lifecycle::{
    BackendInfo, Engine, EngineSource, current_engine, global_registry, list_backends,
    list_backends_json, pop_scoped_engine, push_scoped_engine, register_analytics_plugin,
    register_kernel_plugin, register_shard_plugin, reset_engine, resolve_engine,
    resolve_engine_with_source, set_engine, set_engine_by_name, unregister_plugin, with_engine,
};
use lifecycle::{UnattachedGraphScopePlaceholder, UncompiledGpuPlaceholder};
pub use operator::{
    AUTO_GPU_MIN_COSINE_OPS, AUTO_GPU_MIN_EDGES, AUTO_GPU_MIN_MINHASH_PAIRS, RuleBinding,
};
pub use registration::{
    BackendPlugins, BackendRegistration, BackendRegistry, BuiltinGpu, RegistrySnapshot,
    install_builtins,
};
