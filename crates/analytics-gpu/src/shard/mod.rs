//! Physical GPU execution for distributed workers. Only the plugin is public.
mod layout;
mod plugin;
#[cfg(test)]
mod tests;
mod upload;
pub(crate) mod wgpu;

pub use plugin::WgpuShardComputePlugin;
