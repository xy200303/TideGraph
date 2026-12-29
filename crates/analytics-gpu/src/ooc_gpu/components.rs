//! Out-of-Core chunk-streamed GPU Shiloach-Vishkin `WCC`.

use super::pipeline::ooc_pipelines;
use super::upload::{OocChunkParams, upload_chunk_buffers};
use crate::gpu_analytics::{dispatch_threads_2d, read_back_u32};
use tg_core::{DiskGraphCatalog, Result};
use tg_kernels_gpu::gpu_wgpu::shared_wgpu_context;
use wgpu::util::DeviceExt;

/// Out-of-core streaming GPU Shiloach-Vishkin WCC (`*_ooc_gpu_wgpu`).
pub fn wcc_ooc_gpu_wgpu(catalog: &DiskGraphCatalog) -> Result<Vec<u32>> {
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(Vec::new());
    }
    let ctx = shared_wgpu_context()?;
    let uniform_bytes = size_of::<OocChunkParams>();
    let workspace = (catalog.num_edges > 0)
        .then(|| {
            crate::gpu_analytics::memory::DiskFrontier::begin(&ctx, catalog, "wcc", uniform_bytes)
        })
        .transpose()?;
    let mut init_parents = crate::gpu_analytics::memory::staging(n)?;
    init_parents.extend(0..n as u32);
    let Some(workspace) = workspace else {
        return Ok(init_parents);
    };
    let pipes = ooc_pipelines(&ctx);
    let device = &ctx.device;
    let queue = &ctx.queue;
    let byte_len = (n * std::mem::size_of::<u32>()) as u64;

    let parents_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ooc_sv_parents"),
        contents: bytemuck::cast_slice(&init_parents),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    drop(init_parents);
    let jump_params = OocChunkParams {
        start_node: n as u32,
        chunk_nodes: 0,
        param_a: 0,
        param_b: 0,
    };
    let jump_param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ooc_sv_jump_params"),
        contents: bytemuck::bytes_of(&jump_params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let jump_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ooc_sv_jump_bg"),
        layout: &pipes.sv_jump.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: jump_param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: parents_buf.as_entire_binding(),
            },
        ],
    });
    let flag_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ooc_sv_flag_stage"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let (jwx, jwy) = dispatch_threads_2d(n, 64);
    let jump_rounds = ((n as f32).log2().ceil() as usize).max(2);

    // A successful hook lowers an ID. Require a complete, unchanged round.
    loop {
        let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_sv_flag"),
            contents: bytemuck::bytes_of(&0_u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        catalog.stream_chunks_ping_pong(|chunk| {
            if chunk.num_nodes == 0 || chunk.indices.is_empty() {
                return Ok(());
            }
            let _upload = workspace.admit(&chunk, uniform_bytes, 0)?;
            let (ip_buf, idx_buf, _) = upload_chunk_buffers(device, &chunk, false)?;
            let params = OocChunkParams {
                start_node: chunk.start_node as u32,
                chunk_nodes: chunk.num_nodes as u32,
                param_a: 0,
                param_b: 0,
            };
            let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ooc_sv_hook_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ooc_sv_hook_bg"),
                layout: &pipes.sv_hook.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: ip_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: idx_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: parents_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: flag_buf.as_entire_binding(),
                    },
                ],
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ooc_sv_hook_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ooc_sv_hook_pass"),
                    timestamp_writes: None,
                });
                let (wx, wy) = dispatch_threads_2d(chunk.num_nodes, 64);
                cpass.set_pipeline(&pipes.sv_hook);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
            Ok(())
        })?;

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ooc_sv_jump_enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ooc_sv_jump_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipes.sv_jump);
            cpass.set_bind_group(0, &jump_bg, &[]);
            for _ in 0..jump_rounds {
                cpass.dispatch_workgroups(jwx, jwy, 1);
            }
        }
        enc.copy_buffer_to_buffer(&flag_buf, 0, &flag_stage, 0, 4);
        queue.submit(Some(enc.finish()));

        let changed = read_back_u32(device, &flag_stage)?;
        if !tg_backend::wcc::changed(&changed)? {
            break;
        }
    }

    let out_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ooc_sv_out_stage"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ooc_sv_copy_out"),
    });
    enc.copy_buffer_to_buffer(&parents_buf, 0, &out_stage, 0, byte_len);
    queue.submit(Some(enc.finish()));

    let mut parents = read_back_u32(device, &out_stage)?;
    tg_backend::wcc::compact(&mut parents, &Default::default())?;
    Ok(parents)
}
