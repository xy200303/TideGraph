//! Resident GPU Pull-SpMV centralities (`PageRank`, `PPR`, `Eigenvector`, `Katz`, `HITS`).

use super::dispatch::{dispatch_threads_2d, dispatch_workgroups_2d};
use super::handle::{GpuCsrHandle, SpmvParams};
use super::readback::mapped_f32;
use tg_backend::{HitsResult, PageRankResult};
use tg_core::{Error, Result};
use wgpu::util::DeviceExt;

// A bounded pair of partial sums per workgroup, even for graphs with billions of edges.
pub(super) fn groups(n: usize) -> usize {
    n.div_ceil(256).clamp(1, 1024)
}

struct Step {
    main: wgpu::BindGroup,
    hubs: Option<wgpu::BindGroup>,
    reduce: wgpu::BindGroup,
    params: SpmvParams,
}

struct Iteration<'a> {
    graph: &'a GpuCsrHandle,
    uniform: wgpu::Buffer,
    teleport: wgpu::Buffer,
    weights: wgpu::Buffer,
    sums: wgpu::Buffer,
    stage: wgpu::Buffer,
    personalized: bool,
}

fn bind<const N: usize>(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    buffers: [&wgpu::Buffer; N],
) -> wgpu::BindGroup {
    let entries: [_; N] = std::array::from_fn(|i| wgpu::BindGroupEntry {
        binding: i as u32,
        resource: buffers[i].as_entire_binding(),
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("spmv"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

impl<'a> Iteration<'a> {
    fn new(graph: &'a GpuCsrHandle, teleport: Option<&[f32]>, rank: bool) -> Self {
        use wgpu::BufferUsages as U;
        let device = &graph.ctx.device;
        let buffer = |name: &'static str, bytes, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let upload = |v: &[f32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spmv input"),
                contents: bytemuck::cast_slice(v),
                usage: U::STORAGE,
            })
        };
        let partial_bytes = 8 * groups(graph.num_nodes) as u64;
        Self {
            graph,
            uniform: buffer(
                "spmv parameters",
                size_of::<SpmvParams>() as u64,
                U::UNIFORM | U::COPY_DST,
            ),
            teleport: upload(teleport.unwrap_or(&[0.])),
            weights: upload(if rank { &graph.out_weight_sums } else { &[0.] }),
            sums: buffer("spmv partials", partial_bytes, U::STORAGE | U::COPY_SRC),
            stage: buffer(
                "spmv readback",
                partial_bytes.max(4 * graph.num_nodes as u64),
                U::MAP_READ | U::COPY_DST,
            ),
            personalized: teleport.is_some(),
        }
    }

    fn pair(&self, initial: &[f32]) -> [wgpu::Buffer; 2] {
        let device = &self.graph.ctx.device;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        [
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spmv initial"),
                contents: bytemuck::cast_slice(initial),
                usage,
            }),
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spmv next"),
                size: std::mem::size_of_val(initial) as u64,
                usage,
                mapped_at_creation: false,
            }),
        ]
    }

    fn steps(
        &self,
        input: &[wgpu::Buffer; 2],
        output: &[wgpu::Buffer; 2],
        use_csc: bool,
        use_norm_w: bool,
        alpha: f32,
    ) -> [Step; 2] {
        let g = self.graph;
        let device = &g.ctx.device;
        let hub_count = if use_csc {
            g.csc_hub_count
        } else {
            g.csr_hub_count
        };
        let (ip_buf, idx_buf, w_buf, hub_buf) = if use_csc {
            (
                &g.csc_indptr_buf,
                &g.csc_srcs_buf,
                if use_norm_w {
                    &g.csc_norm_w_buf
                } else {
                    &g.csc_raw_w_buf
                },
                &g.csc_hub_vids_buf,
            )
        } else {
            (
                &g.csr_indptr_buf,
                &g.csr_indices_buf,
                &g.csr_weights_buf,
                &g.csr_hub_vids_buf,
            )
        };

        std::array::from_fn(|i| {
            // HITS consumes the just-computed authorities in the second pass.
            let src = if use_csc { &input[i] } else { &input[1 - i] };
            let dst = &output[1 - i];
            let args = [
                &self.uniform,
                ip_buf,
                idx_buf,
                w_buf,
                src,
                &self.teleport,
                dst,
            ];
            Step {
                main: bind(device, &g.spmv_pipeline, args),
                hubs: (hub_count > 0).then(|| {
                    bind(
                        device,
                        &g.spmv_hub_pipeline,
                        [
                            &self.uniform,
                            ip_buf,
                            idx_buf,
                            w_buf,
                            src,
                            &self.teleport,
                            dst,
                            hub_buf,
                        ],
                    )
                }),
                reduce: bind(
                    device,
                    &g.reduce_pipeline,
                    [&self.uniform, &output[i], dst, &self.weights, &self.sums],
                ),
                params: SpmvParams {
                    num_nodes: g.num_nodes as u32,
                    alpha_bits: alpha.to_bits(),
                    beta_bits: 0,
                    use_teleport_vec: self.personalized.into(),
                    hub_count,
                    split_hubs: (hub_count > 0).into(),
                    reduction: use_norm_w.into(),
                    scale_bits: 0,
                },
            }
        })
    }

    fn encode(&self) -> wgpu::CommandEncoder {
        self.graph
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spmv"),
            })
    }

    fn reduce(
        &self,
        step: &Step,
        params: SpmvParams,
        mut encoder: wgpu::CommandEncoder,
    ) -> Result<(f32, f32)> {
        let g = self.graph;
        let count = groups(g.num_nodes);
        g.ctx
            .queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&g.reduce_pipeline);
            pass.set_bind_group(0, &step.reduce, &[]);
            pass.dispatch_workgroups(count as u32, 1, 1);
        }
        let len = count as u64 * 8;
        encoder.copy_buffer_to_buffer(&self.sums, 0, &self.stage, 0, len);
        g.ctx.queue.submit(Some(encoder.finish()));
        mapped_f32(&g.ctx.device, &self.stage, len, |partial| {
            let (x, y) = partial
                .as_chunks::<2>()
                .0
                .iter()
                .fold((0f64, 0f64), |(x, y), pair| {
                    (x + f64::from(pair[0]), y + f64::from(pair[1]))
                });
            Ok((x as f32, y as f32))
        })
    }

    fn run(&self, step: &Step, beta: f32, normalize: bool) -> Result<(f32, f32)> {
        let g = self.graph;
        let mut params = step.params;
        params.beta_bits = beta.to_bits();
        let mut encoder = self.encode();
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let (x, y) = dispatch_threads_2d(g.num_nodes, 64);
            pass.set_pipeline(&g.spmv_pipeline);
            pass.set_bind_group(0, &step.main, &[]);
            pass.dispatch_workgroups(x, y, 1);
            if let Some(hubs) = &step.hubs {
                let (x, y) = dispatch_workgroups_2d(params.hub_count);
                pass.set_pipeline(&g.spmv_hub_pipeline);
                pass.set_bind_group(0, hubs, &[]);
                pass.dispatch_workgroups(x, y, 1);
            }
        }
        if !normalize {
            return self.reduce(step, params, encoder);
        }
        params.reduction = 2;
        let (square, _) = self.reduce(step, params, encoder)?;
        params.reduction = 3;
        let inv = if square > 1e-24 && square.is_finite() {
            square.sqrt().recip()
        } else {
            0.
        };
        params.scale_bits = inv.to_bits();
        let (residual, _) = self.reduce(step, params, self.encode())?;
        Ok((residual, inv))
    }

    fn finish(&self, buffer: &wgpu::Buffer, values: &mut [f32]) -> Result<()> {
        let mut encoder = self.encode();
        encoder.copy_buffer_to_buffer(buffer, 0, &self.stage, 0, buffer.size());
        self.graph.ctx.queue.submit(Some(encoder.finish()));
        mapped_f32(&self.graph.ctx.device, &self.stage, buffer.size(), |data| {
            values.copy_from_slice(data);
            Ok(())
        })
    }
}

impl GpuCsrHandle {
    /// Execute lock-free Pull PageRank or Personalized PageRank on cached VRAM CSR (`*_gpu_wgpu`).
    pub fn pagerank_or_ppr_gpu_wgpu(
        &self,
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
        let n = self.num_nodes;
        if n == 0 {
            return Ok(PageRankResult {
                scores: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let output = self.host_budget.reserve_output::<f32>(n)?;

        let _workspace = self.spmv_quota(
            if seeds_opt.is_some() {
                "ppr"
            } else {
                "pagerank"
            },
            seeds_opt.is_some(),
            false,
        )?;
        let tp_vec: Option<Vec<f32>> = match seeds_opt {
            None => None,
            Some(seeds) => {
                if seeds.is_empty() {
                    return Err(Error::InvalidArgument("PPR seeds cannot be empty".into()));
                }
                let mut tv = tg_core::workspace::staging::filled(n, 0.0_f32)?;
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

        let inv_n = 1.0 / (n as f32);
        let mut cur = match &tp_vec {
            Some(tv) => tg_core::workspace::staging::copy(tv)?,
            None => tg_core::workspace::staging::filled(n, inv_n)?,
        };
        let mut iterations = 0_u32;
        let mut residual = f32::MAX;

        let task = Iteration::new(self, tp_vec.as_deref(), true);
        let state = task.pair(&cur);
        let steps = task.steps(&state, &state, true, true, alpha);
        let mut dangling: f32 = cur
            .iter()
            .zip(&self.out_weight_sums)
            .filter(|(_, w)| **w <= 0.)
            .map(|(&p, _)| p)
            .sum();
        for iter in 0..max_iters.max(1) {
            let restart = 1. - alpha + alpha * dangling;
            let beta = if task.personalized {
                restart
            } else {
                restart * inv_n
            };
            (residual, dangling) = task.run(&steps[iter as usize % 2], beta, false)?;
            iterations = iter + 1;
            if residual <= tol_l1 {
                break;
            }
        }
        task.finish(&state[iterations as usize % 2], &mut cur)?;
        Ok(PageRankResult {
            scores: output.into_buffer(cur)?,
            iterations,
            residual_l1: residual,
        })
    }

    /// Execute Eigenvector Centrality on cached VRAM CSR (`*_gpu_wgpu`).
    pub fn eigenvector_gpu_wgpu(&self, max_iters: u32, tol: f32) -> Result<PageRankResult> {
        let n = self.num_nodes;
        if n == 0 {
            return Ok(PageRankResult {
                scores: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let output = self.host_budget.reserve_output::<f32>(n)?;
        let _workspace = self.spmv_quota("eigenvector", false, false)?;
        let init = 1.0 / (n as f32).sqrt();
        let mut cur = tg_core::workspace::staging::filled(n, init)?;
        let mut iterations = 0_u32;
        let mut residual = f32::MAX;

        let task = Iteration::new(self, None, false);
        let state = task.pair(&cur);
        let steps = task.steps(&state, &state, true, false, 1.);
        for iter in 0..max_iters.max(1) {
            let (diff, inv) = task.run(&steps[iter as usize % 2], 0., true)?;
            residual = if inv == 0. { 0. } else { diff };
            iterations = iter + 1;
            if residual <= tol || inv == 0. {
                break;
            }
        }
        task.finish(&state[iterations as usize % 2], &mut cur)?;
        Ok(PageRankResult {
            scores: output.into_buffer(cur)?,
            iterations,
            residual_l1: residual,
        })
    }

    /// Execute Katz Centrality on cached VRAM CSR (`*_gpu_wgpu`).
    pub fn katz_gpu_wgpu(
        &self,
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
        let n = self.num_nodes;
        if n == 0 {
            return Ok(PageRankResult {
                scores: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let output = self.host_budget.reserve_output::<f32>(n)?;
        let _workspace = self.spmv_quota("katz", false, false)?;
        let mut cur = tg_core::workspace::staging::filled(n, 0.0_f32)?;
        let mut iterations = 0_u32;
        let mut residual = f32::MAX;

        let task = Iteration::new(self, None, false);
        let state = task.pair(&cur);
        let steps = task.steps(&state, &state, true, false, alpha);
        for iter in 0..max_iters.max(1) {
            residual = task.run(&steps[iter as usize % 2], beta, false)?.0;
            iterations = iter + 1;
            if residual <= tol {
                break;
            }
        }
        task.finish(&state[iterations as usize % 2], &mut cur)?;
        let norm_sq: f64 = cur.iter().map(|&x| (x as f64) * (x as f64)).sum();
        if norm_sq > 1e-24 && norm_sq.is_finite() {
            let inv = (1.0 / norm_sq.sqrt()) as f32;
            for x in &mut cur {
                *x *= inv;
            }
        }

        Ok(PageRankResult {
            scores: output.into_buffer(cur)?,
            iterations,
            residual_l1: residual,
        })
    }

    /// Execute HITS Hub & Authority power iteration on cached VRAM CSR & CSC (`*_gpu_wgpu`).
    pub fn hits_gpu_wgpu(&self, max_iters: u32, tol: f32) -> Result<HitsResult> {
        let n = self.num_nodes;
        if n == 0 {
            return Ok(HitsResult {
                hubs: Default::default(),
                authorities: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let mut quota = self.host_budget.reserve_output::<[f32; 2]>(n)?;
        let _workspace = self.spmv_quota("hits", false, true)?;
        let init = 1.0 / (n as f32).sqrt();
        let mut hubs = tg_core::workspace::staging::filled(n, init)?;
        let mut auth = tg_core::workspace::staging::filled(n, init)?;
        let mut iterations = 0_u32;
        let mut residual = f32::MAX;

        let task = Iteration::new(self, None, false);
        let h = task.pair(&hubs);
        let a = task.pair(&auth);
        let forward = task.steps(&h, &a, true, false, 1.);
        let reverse = task.steps(&a, &h, false, false, 1.);
        for iter in 0..max_iters.max(1) {
            let i = iter as usize % 2;
            let da = task.run(&forward[i], 0., true)?.0;
            let dh = task.run(&reverse[i], 0., true)?.0;
            residual = dh + da;
            iterations = iter + 1;
            if residual <= tol {
                break;
            }
        }
        task.finish(&h[iterations as usize % 2], &mut hubs)?;
        task.finish(&a[iterations as usize % 2], &mut auth)?;
        Ok(HitsResult {
            hubs: quota.take_buffer(hubs)?,
            authorities: quota.take_buffer(auth)?,
            iterations,
            residual_l1: residual,
        })
    }
}
