//! Process-wide physical `wgpu` device, queue, and Top-K shader pipeline initialization.

use std::sync::{Arc, OnceLock};
use tg_core::{Error, Result};

const WGSL_DOPH_TOPK_SHADER: &str = include_str!("shaders/doph_topk.wgsl");
const WGSL_COSINE_TOPK_SHADER: &str = include_str!("shaders/cosine_topk.wgsl");
const WGSL_COSINE_F16_TOPK_SHADER: &str = include_str!("shaders/cosine_f16_topk.wgsl");
const WGSL_EXACT_JACCARD_TOPK_SHADER: &str = include_str!("shaders/exact_jaccard_topk.wgsl");

/// Maximum `top_k` supported per GPU thread slot in a single pass.
pub const MAX_GPU_TOPK: usize = 128;

/// Shared thread-safe physical `wgpu` device & command queue reused across kernels and analytics.
pub struct WgpuSharedContext {
    /// Physical GPU device handle.
    pub device: wgpu::Device,
    /// GPU command submission queue.
    pub queue: wgpu::Queue,
    /// Shader translation depends on the selected graphics API, not the OS.
    pub backend: wgpu::Backend,
    /// Human-readable hardware adapter name.
    pub adapter_name: String,
    /// Only a known discrete GPU has a separate pool. Treat unknowns conservatively.
    pub shared_memory: bool,
    pub(super) doph_pipeline: wgpu::ComputePipeline,
    pub(super) cosine_pipeline: wgpu::ComputePipeline,
    pub(super) cosine_f16_pipeline: wgpu::ComputePipeline,
    pub(super) jaccard_pipeline: wgpu::ComputePipeline,
}

static WGPU_CTX: OnceLock<std::result::Result<Arc<WgpuSharedContext>, String>> = OnceLock::new();

fn init_wgpu_singleton() -> std::result::Result<Arc<WgpuSharedContext>, String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| "no compatible Vulkan/DX12/Metal GPU adapter detected".to_string())?;

    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        return Err(format!(
            "only CPU software adapter '{}' detected; refusing silent CPU emulation when physical GPU is requested",
            info.name
        ));
    }

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("tidegraph-shared-wgpu-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .map_err(|e| format!("failed to open physical GPU device '{}': {}", info.name, e))?;

    let doph_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("doph_topk_shader"),
        source: wgpu::ShaderSource::Wgsl(WGSL_DOPH_TOPK_SHADER.into()),
    });
    let doph_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("doph_topk_pipeline"),
        layout: None,
        module: &doph_shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let cosine_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cosine_topk_shader"),
        source: wgpu::ShaderSource::Wgsl(WGSL_COSINE_TOPK_SHADER.into()),
    });
    let cosine_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cosine_topk_pipeline"),
        layout: None,
        module: &cosine_shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let cosine_f16_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cosine_f16_topk_shader"),
        source: wgpu::ShaderSource::Wgsl(WGSL_COSINE_F16_TOPK_SHADER.into()),
    });
    let cosine_f16_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cosine_f16_topk_pipeline"),
        layout: None,
        module: &cosine_f16_shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let jaccard_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("jaccard_topk_shader"),
        source: wgpu::ShaderSource::Wgsl(WGSL_EXACT_JACCARD_TOPK_SHADER.into()),
    });
    let jaccard_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("jaccard_topk_pipeline"),
        layout: None,
        module: &jaccard_shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    Ok(Arc::new(WgpuSharedContext {
        device,
        queue,
        backend: info.backend,
        adapter_name: info.name,
        shared_memory: info.device_type != wgpu::DeviceType::DiscreteGpu,
        doph_pipeline,
        cosine_pipeline,
        cosine_f16_pipeline,
        jaccard_pipeline,
    }))
}

/// Acquire the process-wide cached physical [`WgpuSharedContext`].
pub fn shared_wgpu_context() -> Result<Arc<WgpuSharedContext>> {
    match WGPU_CTX.get_or_init(init_wgpu_singleton) {
        Ok(ctx) => Ok(Arc::clone(ctx)),
        Err(reason) => Err(Error::BackendNotAvailable {
            backend: "wgpu".into(),
            reason: reason.clone(),
        }),
    }
}

/// Check whether a physical hardware `wgpu` adapter (excluding `WARP` / `llvmpipe`) is available.
pub fn has_gpu_wgpu_adapter() -> bool {
    shared_wgpu_context().is_ok()
}
