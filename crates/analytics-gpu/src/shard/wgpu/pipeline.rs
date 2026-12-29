//! One pipeline cache for the shared wgpu device. No graph or job buffers live here.
use std::sync::OnceLock;
use tg_kernels_gpu::gpu_wgpu::WgpuSharedContext;

pub(in crate::shard) struct WgpuShardPipelines {
    pub(super) pull_spmv: wgpu::ComputePipeline,
    pub(super) pull_spmv_hub: wgpu::ComputePipeline,
    pub(super) fwd_spmv: wgpu::ComputePipeline,
    pub(super) fwd_spmv_hub: wgpu::ComputePipeline,
    pub(super) degree: wgpu::ComputePipeline,
    pub(super) wcc_edge: wgpu::ComputePipeline,
    pub(super) bfs_coop: wgpu::ComputePipeline,
    pub(super) sssp_coop: wgpu::ComputePipeline,
    pub(super) modularity: wgpu::ComputePipeline,
    pub(super) bip_scatter: wgpu::ComputePipeline,
    pub(super) bip_gather: wgpu::ComputePipeline,
}

static SHARD_PIPELINES: OnceLock<WgpuShardPipelines> = OnceLock::new();

fn compile_pipeline(device: &wgpu::Device, label: &str, wgsl: &str) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

pub(in crate::shard) fn shared_shard_pipelines(
    ctx: &WgpuSharedContext,
) -> &'static WgpuShardPipelines {
    SHARD_PIPELINES.get_or_init(|| {
        let d = &ctx.device;
        WgpuShardPipelines {
            pull_spmv: compile_pipeline(
                d,
                "shard_pull_spmv",
                include_str!("shaders/pull_spmv.wgsl"),
            ),
            pull_spmv_hub: compile_pipeline(
                d,
                "shard_pull_spmv_hub",
                include_str!("shaders/pull_spmv_hub.wgsl"),
            ),
            fwd_spmv: compile_pipeline(d, "shard_fwd_spmv", include_str!("shaders/fwd_spmv.wgsl")),
            fwd_spmv_hub: compile_pipeline(
                d,
                "shard_fwd_spmv_hub",
                include_str!("shaders/fwd_spmv_hub.wgsl"),
            ),
            degree: compile_pipeline(d, "shard_degree", include_str!("shaders/degree.wgsl")),
            wcc_edge: compile_pipeline(d, "shard_wcc_edge", include_str!("shaders/wcc_edge.wgsl")),
            bfs_coop: compile_pipeline(d, "shard_bfs_coop", include_str!("shaders/bfs_coop.wgsl")),
            sssp_coop: compile_pipeline(
                d,
                "shard_sssp_coop",
                include_str!("shaders/sssp_coop.wgsl"),
            ),
            modularity: compile_pipeline(
                d,
                "shard_modularity",
                include_str!("shaders/modularity.wgsl"),
            ),
            bip_scatter: compile_pipeline(
                d,
                "shard_bip_scatter",
                include_str!("shaders/bip_scatter.wgsl"),
            ),
            bip_gather: compile_pipeline(
                d,
                "shard_bip_gather",
                include_str!("shaders/bip_gather.wgsl"),
            ),
        }
    })
}
