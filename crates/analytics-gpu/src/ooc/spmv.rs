//! Out-of-Core Push/Pull SpMV centralities (`PageRank`, `PPR`, `Eigenvector`, `Katz`, `HITS`).

use super::pipeline::ooc_pipelines;
use super::upload::{OocChunkParams, scan_out_weight_sums, upload_chunk_buffers};
use crate::resident::{dispatch_threads_2d, mapped_f32, normalize_host_l2};
use tg_backend::{HitsResult, PageRankResult};
use tg_core::{DiskGraphCatalog, Error, Result};
use tg_kernels_gpu::wgpu::{WgpuSharedContext, shared_wgpu_context};
use wgpu::util::DeviceExt;

fn push_pipeline(ctx: &WgpuSharedContext) -> Result<&'static wgpu::ComputePipeline> {
    static PUSH: std::sync::OnceLock<wgpu::ComputePipeline> = std::sync::OnceLock::new();
    crate::compute::cas_pipeline(
        ctx,
        &PUSH,
        "ooc_push_spmv",
        include_str!("shaders/push_spmv.wgsl"),
    )
}

#[allow(clippy::too_many_arguments)]
fn run_ooc_push_spmv_step(
    ctx: &WgpuSharedContext,
    pipeline: &wgpu::ComputePipeline,
    catalog: &DiskGraphCatalog,
    cur_vec: &[f32],
    base_init: &[f32],
    inv_out_buf: &wgpu::Buffer,
    alpha: f32,
    use_norm_w: bool,
    next: &mut [f32],
) -> Result<()> {
    let n = catalog.num_nodes;
    let device = &ctx.device;
    let queue = &ctx.queue;
    let byte_len = (n * std::mem::size_of::<f32>()) as u64;

    let cur_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ooc_cur_vec"),
        contents: bytemuck::cast_slice(cur_vec),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let accum_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ooc_accum_bits"),
        contents: bytemuck::cast_slice(base_init),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });

    catalog.stream_chunks_ping_pong(|chunk| {
        if chunk.num_nodes == 0 || chunk.indices.is_empty() {
            return Ok(());
        }
        let (ip_buf, idx_buf, w_buf_opt) = upload_chunk_buffers(device, &chunk, true)?;
        let Some(w_buf) = w_buf_opt else {
            return Ok(());
        };
        let params = OocChunkParams {
            start_node: chunk.start_node as u32,
            chunk_nodes: chunk.num_nodes as u32,
            param_a: alpha.to_bits(),
            param_b: u32::from(use_norm_w),
        };
        let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_spmv_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ooc_spmv_bg"),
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
                    resource: cur_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: inv_out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: accum_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ooc_spmv_enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ooc_spmv_pass"),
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

    let stage_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ooc_spmv_stage"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ooc_spmv_copy"),
    });
    enc.copy_buffer_to_buffer(&accum_buf, 0, &stage_buf, 0, byte_len);
    queue.submit(Some(enc.finish()));
    mapped_f32(device, &stage_buf, byte_len, |data| {
        next.copy_from_slice(data);
        Ok(())
    })
}

/// Out-of-core streaming GPU PageRank & Personalized PageRank (`*_ooc_gpu_wgpu`).
pub fn pagerank_or_ppr_ooc_gpu_wgpu(
    catalog: &DiskGraphCatalog,
    seeds_opt: Option<&[u32]>,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
) -> Result<PageRankResult> {
    if !(0.0..1.0).contains(&alpha) {
        return Err(Error::InvalidArgument(format!(
            "alpha {} must lie in [0.0, 1.0)",
            alpha
        )));
    }
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(PageRankResult {
            scores: Default::default(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    let ws = catalog.workspace();

    let tp_vec = match seeds_opt {
        None => None,
        Some(seeds) => {
            if seeds.is_empty() {
                return Err(Error::InvalidArgument("PPR seeds cannot be empty".into()));
            }
            let mut tv = ws.alloc_filled(n, 0.0_f32)?;
            for &sid in seeds {
                if (sid as usize) >= n {
                    return Err(Error::InvalidArgument(format!(
                        "PPR seed {} >= num_nodes {}",
                        sid, n
                    )));
                }
                tv[sid as usize] += 1.0;
            }
            let s: f32 = tv.iter().sum();
            for x in &mut tv {
                *x /= s;
            }
            Some(tv)
        }
    };

    let ctx = shared_wgpu_context()?;
    let pipeline = push_pipeline(&ctx)?;
    let (out_sums, inv_out) = scan_out_weight_sums(catalog)?;
    let inv_out_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_inv_out"),
            contents: bytemuck::cast_slice(&inv_out),
            usage: wgpu::BufferUsages::STORAGE,
        });

    drop(inv_out);
    let inv_n = 1.0 / (n as f32);
    let mut cur = match &tp_vec {
        Some(tv) => ws.copy(tv)?,
        None => ws.alloc_filled(n, inv_n)?,
    };
    let mut base_init = ws.alloc_filled(n, 0.0_f32)?;
    let mut next = ws.alloc_filled(n, 0.0_f32)?;
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        let dangling_sum: f32 = cur
            .iter()
            .zip(out_sums.iter())
            .map(|(&p, &ow)| if ow <= 0.0 { p } else { 0.0 })
            .sum();
        let restart_mass = (1.0 - alpha) + alpha * dangling_sum;
        match &tp_vec {
            Some(tv) => {
                for i in 0..n {
                    base_init[i] = restart_mass * tv[i];
                }
            }
            None => base_init.fill(restart_mass * inv_n),
        }

        run_ooc_push_spmv_step(
            &ctx,
            pipeline,
            catalog,
            &cur,
            &base_init,
            &inv_out_buf,
            alpha,
            true,
            &mut next,
        )?;
        residual = next
            .iter()
            .zip(cur.iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        std::mem::swap(&mut cur, &mut next);
        iterations = iter + 1;
        if residual <= tol_l1 {
            break;
        }
    }

    Ok(PageRankResult {
        scores: cur.into_result()?,
        iterations,
        residual_l1: residual,
    })
}

/// Out-of-core streaming GPU Eigenvector Centrality (`*_ooc_gpu_wgpu`).
pub fn eigenvector_ooc_gpu_wgpu(
    catalog: &DiskGraphCatalog,
    max_iters: u32,
    tol: f32,
) -> Result<PageRankResult> {
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(PageRankResult {
            scores: Default::default(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    let ws = catalog.workspace();
    let ctx = shared_wgpu_context()?;
    let pipeline = push_pipeline(&ctx)?;
    let dummy_inv_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_dummy_inv"),
            contents: bytemuck::bytes_of(&0.0_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });

    let init = 1.0 / (n as f32).sqrt();
    let mut cur = ws.alloc_filled(n, init)?;
    let zero_base = ws.alloc_filled(n, 0.0_f32)?;
    let mut next = ws.alloc_filled(n, 0.0_f32)?;
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        run_ooc_push_spmv_step(
            &ctx,
            pipeline,
            catalog,
            &cur,
            &zero_base,
            &dummy_inv_buf,
            1.0,
            false,
            &mut next,
        )?;
        let norm_sq: f64 = next.iter().map(|&x| (x as f64) * (x as f64)).sum();
        if norm_sq <= 1e-24 {
            next.fill(0.0);
            return Ok(PageRankResult {
                scores: next.into_result()?,
                iterations: iter + 1,
                residual_l1: 0.0,
            });
        }
        let inv = (1.0 / norm_sq.sqrt()) as f32;
        for x in &mut next {
            *x *= inv;
        }
        residual = next
            .iter()
            .zip(cur.iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        std::mem::swap(&mut cur, &mut next);
        iterations = iter + 1;
        if residual <= tol {
            break;
        }
    }

    Ok(PageRankResult {
        scores: cur.into_result()?,
        iterations,
        residual_l1: residual,
    })
}

/// Out-of-core streaming GPU Katz Centrality (`*_ooc_gpu_wgpu`).
pub fn katz_ooc_gpu_wgpu(
    catalog: &DiskGraphCatalog,
    alpha: f32,
    beta: f32,
    max_iters: u32,
    tol: f32,
) -> Result<PageRankResult> {
    if alpha <= 0.0 || !alpha.is_finite() || !beta.is_finite() {
        return Err(Error::InvalidArgument(
            "Katz alpha must be > 0 and finite, beta must be finite".into(),
        ));
    }
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(PageRankResult {
            scores: Default::default(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    let ws = catalog.workspace();
    let ctx = shared_wgpu_context()?;
    let pipeline = push_pipeline(&ctx)?;
    let dummy_inv_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_dummy_inv"),
            contents: bytemuck::bytes_of(&0.0_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });

    let mut cur = ws.alloc_filled(n, 0.0_f32)?;
    let beta_base = ws.alloc_filled(n, beta)?;
    let mut next = ws.alloc_filled(n, 0.0_f32)?;
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        run_ooc_push_spmv_step(
            &ctx,
            pipeline,
            catalog,
            &cur,
            &beta_base,
            &dummy_inv_buf,
            alpha,
            false,
            &mut next,
        )?;
        residual = next
            .iter()
            .zip(cur.iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        std::mem::swap(&mut cur, &mut next);
        iterations = iter + 1;
        if residual <= tol {
            break;
        }
    }

    normalize_host_l2(&mut cur);
    Ok(PageRankResult {
        scores: cur.into_result()?,
        iterations,
        residual_l1: residual,
    })
}

/// Out-of-core streaming GPU HITS (`*_ooc_gpu_wgpu`).
pub fn hits_ooc_gpu_wgpu(
    catalog: &DiskGraphCatalog,
    max_iters: u32,
    tol: f32,
) -> Result<HitsResult> {
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(HitsResult {
            hubs: Default::default(),
            authorities: Default::default(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    let ws = catalog.workspace();
    let ctx = shared_wgpu_context()?;
    let pipeline = push_pipeline(&ctx)?;
    let pipes = ooc_pipelines(&ctx);
    let device = &ctx.device;
    let queue = &ctx.queue;
    let byte_len = (n * std::mem::size_of::<f32>()) as u64;
    let dummy_inv_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ooc_dummy_inv"),
        contents: bytemuck::bytes_of(&0.0_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let init = 1.0 / (n as f32).sqrt();
    let mut hubs = ws.alloc_filled(n, init)?;
    let mut auth = ws.alloc_filled(n, init)?;
    let zero_base = ws.alloc_filled(n, 0.0_f32)?;
    let mut next_auth = ws.alloc_filled(n, 0.0_f32)?;
    let mut next_hubs = ws.alloc_filled(n, 0.0_f32)?;
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        // 1. Authority step: next_auth = A^T * hubs via chunked Push SpMV
        run_ooc_push_spmv_step(
            &ctx,
            pipeline,
            catalog,
            &hubs,
            &zero_base,
            &dummy_inv_buf,
            1.0,
            false,
            &mut next_auth,
        )?;
        normalize_host_l2(&mut next_auth);

        // 2. Hub step: next_hubs = A * next_auth via lock-free chunked Pull CSR
        let auth_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_auth_vec"),
            contents: bytemuck::cast_slice(&next_auth),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hub_out_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_hub_out"),
            contents: bytemuck::cast_slice(&zero_base),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        catalog.stream_chunks_ping_pong(|chunk| {
            if chunk.num_nodes == 0 {
                return Ok(());
            }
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
                label: Some("ooc_hub_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ooc_hub_bg"),
                layout: &pipes.pull_chunk.get_bind_group_layout(0),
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
                        resource: auth_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: hub_out_buf.as_entire_binding(),
                    },
                ],
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ooc_hub_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ooc_hub_pass"),
                    timestamp_writes: None,
                });
                let (wx, wy) = dispatch_threads_2d(chunk.num_nodes, 64);
                cpass.set_pipeline(&pipes.pull_chunk);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
            Ok(())
        })?;

        let stage_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ooc_hub_stage"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ooc_hub_copy"),
        });
        enc.copy_buffer_to_buffer(&hub_out_buf, 0, &stage_buf, 0, byte_len);
        queue.submit(Some(enc.finish()));
        mapped_f32(device, &stage_buf, byte_len, |data| {
            next_hubs.copy_from_slice(data);
            Ok(())
        })?;
        normalize_host_l2(&mut next_hubs);

        let dh: f32 = next_hubs
            .iter()
            .zip(hubs.iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        let da: f32 = next_auth
            .iter()
            .zip(auth.iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        residual = dh + da;
        std::mem::swap(&mut hubs, &mut next_hubs);
        std::mem::swap(&mut auth, &mut next_auth);
        iterations = iter + 1;
        if residual <= tol {
            break;
        }
    }

    Ok(HitsResult {
        hubs: hubs.into_result()?,
        authorities: auth.into_result()?,
        iterations,
        residual_l1: residual,
    })
}
