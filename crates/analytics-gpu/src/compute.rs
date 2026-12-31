//! Shared buffer setup and synchronous readback for 64-thread wgpu kernels.
use crate::resident::dispatch_threads_2d;
use std::sync::OnceLock;
use tg_core::{Error, Result};
use tg_kernels_gpu::wgpu::WgpuSharedContext;
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline, Device};

// Naga 23 cannot lower atomicCompareExchangeWeak to HLSL. Keep these
// shaders out of the common pipeline caches so unrelated operators still run.
pub(crate) fn cas_pipeline(
    ctx: &WgpuSharedContext,
    cache: &'static OnceLock<ComputePipeline>,
    name: &str,
    src: &str,
) -> Result<&'static ComputePipeline> {
    check_compare_exchange(ctx.backend, name)?;
    Ok(cache.get_or_init(|| compile(&ctx.device, name, src)))
}

fn check_compare_exchange(backend: wgpu::Backend, name: &str) -> Result<()> {
    if backend == wgpu::Backend::Dx12 {
        return Err(Error::BackendUnsupported {
            backend: "wgpu".into(),
            algorithm: name.into(),
            reason: "the DX12 shader compiler does not support atomicCompareExchangeWeak".into(),
        });
    }
    Ok(())
}

pub(crate) fn compile(d: &Device, name: &str, src: &str) -> ComputePipeline {
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(name),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

pub(crate) fn buffer(d: &Device, label: &str, words: usize, usage: Usage) -> Buffer {
    d.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (words.max(1) * 4) as u64,
        usage,
        mapped_at_creation: false,
    })
}

pub(crate) fn bind<const N: usize>(
    d: &Device,
    pipeline: &ComputePipeline,
    items: [&Buffer; N],
) -> wgpu::BindGroup {
    let entries: [wgpu::BindGroupEntry<'_>; N] = std::array::from_fn(|i| wgpu::BindGroupEntry {
        binding: i as u32,
        resource: items[i].as_entire_binding(),
    });
    d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("compute bindings"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

pub(crate) fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    pipe: &ComputePipeline,
    bindings: &wgpu::BindGroup,
    threads: usize,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, bindings, &[]);
    let (x, y) = dispatch_threads_2d(threads, 64);
    pass.dispatch_workgroups(x, y, 1);
}

pub(crate) fn read<T>(
    d: &Device,
    stage: &Buffer,
    words: usize,
    consume: impl FnOnce(&[u32]) -> T,
) -> Result<T> {
    let slice = stage.slice(..(words * 4) as u64);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    d.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| Error::Internal(e.to_string()))?
        .map_err(|e| Error::Runtime(e.to_string()))?;

    let out = {
        let mapped = slice.get_mapped_range();
        consume(bytemuck::cast_slice(&mapped))
    };
    stage.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_exchange_is_gated_by_graphics_api() {
        assert!(matches!(
            check_compare_exchange(wgpu::Backend::Dx12, "shard_wcc_edge"),
            Err(Error::BackendUnsupported { .. })
        ));
        for backend in [wgpu::Backend::Metal, wgpu::Backend::Vulkan] {
            assert!(check_compare_exchange(backend, "shard_wcc_edge").is_ok());
        }
    }
}
