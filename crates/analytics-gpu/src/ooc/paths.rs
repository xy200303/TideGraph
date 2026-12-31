//! Out-of-Core chunk-streamed GPU `BFS` and `SSSP`.

use super::pipeline::ooc_pipelines;
use super::upload::{OocChunkParams, upload_chunk_buffers};
use crate::resident::{dispatch_threads_2d, read_back_f32, read_back_u32};
use tg_backend::UNREACHABLE_HOP;
use tg_core::{DiskGraphCatalog, Error, Result};
use tg_kernels_gpu::wgpu::shared_wgpu_context;
use wgpu::util::DeviceExt;

/// Out-of-core streaming GPU BFS (`*_ooc_gpu_wgpu`).
pub fn bfs_ooc_gpu_wgpu(catalog: &DiskGraphCatalog, source: u32) -> Result<Vec<u32>> {
    let n = catalog.num_nodes;
    if (source as usize) >= n {
        return Err(Error::InvalidArgument(format!(
            "BFS source {} >= num_nodes {}",
            source, n
        )));
    }
    let mut init_dist = catalog.workspace().alloc_filled(n, UNREACHABLE_HOP)?;
    init_dist[source as usize] = 0;
    if catalog.num_edges == 0 {
        return Ok(init_dist.into_column());
    }

    let ctx = shared_wgpu_context()?;
    let pipes = ooc_pipelines(&ctx);
    let device = &ctx.device;
    let queue = &ctx.queue;
    let dist_bytes = (n * std::mem::size_of::<u32>()) as u64;

    let dist_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ooc_bfs_dist"),
        contents: bytemuck::cast_slice(&init_dist),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    drop(init_dist);
    let flag_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ooc_bfs_flag_stage"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    for depth in 0..(n as u32) {
        let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_bfs_flag"),
            contents: bytemuck::bytes_of(&0_u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        catalog.stream_chunks_ping_pong(|chunk| {
            if chunk.num_nodes == 0 || chunk.indices.is_empty() {
                return Ok(());
            }
            let (ip_buf, idx_buf, _) = upload_chunk_buffers(device, &chunk, false)?;
            let params = OocChunkParams {
                start_node: chunk.start_node as u32,
                chunk_nodes: chunk.num_nodes as u32,
                param_a: depth,
                param_b: 0,
            };
            let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ooc_bfs_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ooc_bfs_bg"),
                layout: &pipes.push_bfs.get_bind_group_layout(0),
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
                        resource: dist_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: flag_buf.as_entire_binding(),
                    },
                ],
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ooc_bfs_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ooc_bfs_pass"),
                    timestamp_writes: None,
                });
                let (wx, wy) = dispatch_threads_2d(chunk.num_nodes, 64);
                cpass.set_pipeline(&pipes.push_bfs);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
            Ok(())
        })?;

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ooc_bfs_flag_copy"),
        });
        enc.copy_buffer_to_buffer(&flag_buf, 0, &flag_stage, 0, 4);
        queue.submit(Some(enc.finish()));
        let changed = read_back_u32(device, &flag_stage)?;
        if changed.first().copied().unwrap_or(0) == 0 {
            break;
        }
    }

    let out_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ooc_bfs_out_stage"),
        size: dist_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ooc_bfs_copy_out"),
    });
    enc.copy_buffer_to_buffer(&dist_buf, 0, &out_stage, 0, dist_bytes);
    queue.submit(Some(enc.finish()));
    read_back_u32(device, &out_stage)
}

/// Out-of-core streaming GPU SSSP (`*_ooc_gpu_wgpu`).
pub fn sssp_ooc_gpu_wgpu(catalog: &DiskGraphCatalog, source: u32) -> Result<Vec<f32>> {
    let n = catalog.num_nodes;
    if (source as usize) >= n {
        return Err(Error::InvalidArgument(format!(
            "SSSP source {} >= num_nodes {}",
            source, n
        )));
    }
    let mut init_dist = catalog.workspace().alloc_filled(n, f32::INFINITY)?;
    init_dist[source as usize] = 0.0;
    if catalog.num_edges == 0 {
        return Ok(init_dist.into_column());
    }

    let ctx = shared_wgpu_context()?;
    static SSSP: std::sync::OnceLock<wgpu::ComputePipeline> = std::sync::OnceLock::new();
    let pipeline = crate::compute::cas_pipeline(
        &ctx,
        &SSSP,
        "ooc_push_sssp",
        include_str!("shaders/push_sssp.wgsl"),
    )?;
    let workspace = crate::resident::memory::DiskFrontier::begin(&ctx, catalog, "sssp", 0)?;
    let device = &ctx.device;
    let queue = &ctx.queue;
    let dist_bytes = (n * std::mem::size_of::<f32>()) as u64;

    let dist_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ooc_sssp_dist"),
        contents: bytemuck::cast_slice(&init_dist),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    drop(init_dist);
    let flag_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ooc_sssp_flag_stage"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    for step in 0..n {
        let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_sssp_flag"),
            contents: bytemuck::bytes_of(&0_u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        catalog.stream_chunks_ping_pong(|chunk| {
            if step == 0 {
                for &w in &chunk.weights {
                    if w < 0.0 || !w.is_finite() {
                        return Err(Error::InvalidArgument(
                            "SSSP requires finite non-negative edge weights".into(),
                        ));
                    }
                }
            }
            if chunk.num_nodes == 0 || chunk.indices.is_empty() {
                return Ok(());
            }
            let _upload =
                workspace.admit(&chunk, size_of::<OocChunkParams>(), chunk.weights.len())?;
            let (ip_buf, idx_buf, w_buf_opt) = upload_chunk_buffers(device, &chunk, true)?;
            let Some(w_buf) = w_buf_opt else {
                return Ok(());
            };
            let params = OocChunkParams {
                start_node: chunk.start_node as u32,
                chunk_nodes: chunk.num_nodes as u32,
                param_a: 0,
                param_b: 0,
            };
            let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ooc_sssp_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ooc_sssp_bg"),
                layout: &pipeline.get_bind_group_layout(0),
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
                        resource: w_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: dist_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: flag_buf.as_entire_binding(),
                    },
                ],
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ooc_sssp_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ooc_sssp_pass"),
                    timestamp_writes: None,
                });
                let (wx, wy) = dispatch_threads_2d(chunk.num_nodes, 64);
                cpass.set_pipeline(pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
            Ok(())
        })?;

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ooc_sssp_flag_copy"),
        });
        enc.copy_buffer_to_buffer(&flag_buf, 0, &flag_stage, 0, 4);
        queue.submit(Some(enc.finish()));
        let changed = read_back_u32(device, &flag_stage)?;
        if changed.first().copied().unwrap_or(0) == 0 {
            break;
        }
    }

    let out_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ooc_sssp_out_stage"),
        size: dist_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ooc_sssp_copy_out"),
    });
    enc.copy_buffer_to_buffer(&dist_buf, 0, &out_stage, 0, dist_bytes);
    queue.submit(Some(enc.finish()));
    read_back_f32(device, &out_stage)
}
