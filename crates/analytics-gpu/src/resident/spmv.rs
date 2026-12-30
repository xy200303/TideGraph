//! Resident GPU Pull-SpMV centralities (`PageRank`, `PPR`, `Eigenvector`, `Katz`, `HITS`).

use super::dispatch::{dispatch_threads_2d, dispatch_workgroups_2d};
use super::handle::{GpuCsrHandle, SpmvParams};
use super::readback::{normalize_host_l2, read_back_f32};
use tg_backend::{HitsResult, PageRankResult};
use tg_core::{Error, Result};
use wgpu::util::DeviceExt;

impl GpuCsrHandle {
    fn run_spmv_step(
        &self,
        use_csc: bool,
        use_norm_w: bool,
        cur_vec: &[f32],
        alpha: f32,
        beta: f32,
        teleport_opt: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let n = self.num_nodes;
        if n == 0 {
            return Ok(Default::default());
        }
        let device = &self.ctx.device;
        let queue = &self.ctx.queue;
        let hub_count = if use_csc {
            self.csc_hub_count
        } else {
            self.csr_hub_count
        };

        let params = SpmvParams {
            num_nodes: n as u32,
            alpha_bits: alpha.to_bits(),
            beta_bits: beta.to_bits(),
            use_teleport_vec: u32::from(teleport_opt.is_some()),
            hub_count,
            split_hubs: u32::from(hub_count > 0),
            _pad0: 0,
            _pad1: 0,
        };
        let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("spmv_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let cur_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cur_vec"),
            contents: bytemuck::cast_slice(cur_vec),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dummy_tp = [0.0_f32];
        let tp_slice = teleport_opt.unwrap_or(&dummy_tp);
        let tp_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tp_vec"),
            contents: bytemuck::cast_slice(tp_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let byte_len = (n * std::mem::size_of::<f32>()) as u64;
        let next_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("next_vec"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stage_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage_vec"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (ip_buf, idx_buf, w_buf, hub_buf) = if use_csc {
            (
                &self.csc_indptr_buf,
                &self.csc_srcs_buf,
                if use_norm_w {
                    &self.csc_norm_w_buf
                } else {
                    &self.csc_raw_w_buf
                },
                &self.csc_hub_vids_buf,
            )
        } else {
            (
                &self.csr_indptr_buf,
                &self.csr_indices_buf,
                &self.csr_weights_buf,
                &self.csr_hub_vids_buf,
            )
        };

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spmv_bg"),
            layout: &self.spmv_pipeline.get_bind_group_layout(0),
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
                    resource: tp_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: next_buf.as_entire_binding(),
                },
            ],
        });

        let hub_bg_opt = if hub_count > 0 {
            Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spmv_hub_bg"),
                layout: &self.spmv_hub_pipeline.get_bind_group_layout(0),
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
                        resource: tp_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: next_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: hub_buf.as_entire_binding(),
                    },
                ],
            }))
        } else {
            None
        };

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spmv_enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spmv_pass"),
                timestamp_writes: None,
            });
            let (wx, wy) = dispatch_threads_2d(n, 64);
            cpass.set_pipeline(&self.spmv_pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(wx, wy, 1);

            if let Some(ref hub_bg) = hub_bg_opt {
                let (hx, hy) = dispatch_workgroups_2d(hub_count);
                cpass.set_pipeline(&self.spmv_hub_pipeline);
                cpass.set_bind_group(0, hub_bg, &[]);
                cpass.dispatch_workgroups(hx, hy, 1);
            }
        }
        enc.copy_buffer_to_buffer(&next_buf, 0, &stage_buf, 0, byte_len);
        queue.submit(Some(enc.finish()));

        read_back_f32(device, &stage_buf)
    }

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

        for iter in 0..max_iters.max(1) {
            let dangling_sum: f32 = cur
                .iter()
                .zip(self.out_weight_sums.iter())
                .map(|(&p, &ow)| if ow <= 0.0 { p } else { 0.0 })
                .sum();
            let restart_mass = (1.0 - alpha) + alpha * dangling_sum;
            let next = match &tp_vec {
                Some(tv) => self.run_spmv_step(true, true, &cur, alpha, restart_mass, Some(tv))?,
                None => self.run_spmv_step(true, true, &cur, alpha, restart_mass * inv_n, None)?,
            };
            residual = next
                .iter()
                .zip(cur.iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum();
            cur = next;
            iterations = iter + 1;
            if residual <= tol_l1 {
                break;
            }
        }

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

        for iter in 0..max_iters.max(1) {
            let mut next = self.run_spmv_step(true, false, &cur, 1.0, 0.0, None)?;
            let norm_sq: f64 = next.iter().map(|&x| (x as f64) * (x as f64)).sum();
            if norm_sq <= 1e-24 {
                next.fill(0.0);
                return Ok(PageRankResult {
                    scores: output.into_buffer(next)?,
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
            cur = next;
            iterations = iter + 1;
            if residual <= tol {
                break;
            }
        }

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

        for iter in 0..max_iters.max(1) {
            let next = self.run_spmv_step(true, false, &cur, alpha, beta, None)?;
            residual = next
                .iter()
                .zip(cur.iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum();
            cur = next;
            iterations = iter + 1;
            if residual <= tol {
                break;
            }
        }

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

        for iter in 0..max_iters.max(1) {
            let mut next_auth = self.run_spmv_step(true, false, &hubs, 1.0, 0.0, None)?;
            normalize_host_l2(&mut next_auth);
            let mut next_hubs = self.run_spmv_step(false, false, &next_auth, 1.0, 0.0, None)?;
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
            hubs = next_hubs;
            auth = next_auth;
            iterations = iter + 1;
            if residual <= tol {
                break;
            }
        }

        Ok(HitsResult {
            hubs: quota.take_buffer(hubs)?,
            authorities: quota.take_buffer(auth)?,
            iterations,
            residual_l1: residual,
        })
    }
}
