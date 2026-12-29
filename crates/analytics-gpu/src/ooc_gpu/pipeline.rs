//! Cached `OnceLock` compute pipelines for Out-of-Core chunk-streamed GPU operators.

use crate::gpu_analytics::WGSL_SV_JUMP_SHADER;
use std::sync::OnceLock;
use tg_kernels_gpu::gpu_wgpu::WgpuSharedContext;

const WGSL_OOC_PUSH_SPMV_SHADER: &str = include_str!("shaders/push_spmv.wgsl");
const WGSL_OOC_PULL_CHUNK_SHADER: &str = include_str!("shaders/pull_chunk.wgsl");
const WGSL_OOC_PUSH_BFS_SHADER: &str = include_str!("shaders/push_bfs.wgsl");
const WGSL_OOC_PUSH_SSSP_SHADER: &str = include_str!("shaders/push_sssp.wgsl");
const WGSL_OOC_SV_HOOK_SHADER: &str = include_str!("shaders/sv_hook.wgsl");

pub(super) struct OocGpuPipelines {
    pub(super) push_spmv: wgpu::ComputePipeline,
    pub(super) pull_chunk: wgpu::ComputePipeline,
    pub(super) push_bfs: wgpu::ComputePipeline,
    pub(super) push_sssp: wgpu::ComputePipeline,
    pub(super) sv_hook: wgpu::ComputePipeline,
    pub(super) sv_jump: wgpu::ComputePipeline,
}

static OOC_PIPELINES: OnceLock<OocGpuPipelines> = OnceLock::new();

pub(super) fn ooc_pipelines(ctx: &WgpuSharedContext) -> &'static OocGpuPipelines {
    OOC_PIPELINES.get_or_init(|| {
        let device = &ctx.device;
        let make = |label: &str, wgsl: &str| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        OocGpuPipelines {
            push_spmv: make("ooc_push_spmv", WGSL_OOC_PUSH_SPMV_SHADER),
            pull_chunk: make("ooc_pull_chunk", WGSL_OOC_PULL_CHUNK_SHADER),
            push_bfs: make("ooc_push_bfs", WGSL_OOC_PUSH_BFS_SHADER),
            push_sssp: make("ooc_push_sssp", WGSL_OOC_PUSH_SSSP_SHADER),
            sv_hook: make("ooc_sv_hook", WGSL_OOC_SV_HOOK_SHADER),
            sv_jump: make("ooc_sv_jump", WGSL_SV_JUMP_SHADER),
        }
    })
}
