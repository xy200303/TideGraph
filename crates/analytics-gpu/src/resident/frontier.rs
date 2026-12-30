//! Resident GPU frontier and pointer-jumping kernels (`BFS`, `SSSP`, Shiloach-Vishkin `WCC`).

use super::dispatch::{dispatch_threads_2d, dispatch_workgroups_2d};
use super::handle::{FrontierParams, GpuCsrHandle};
use super::readback::{read_back_f32, read_back_u32};
use tg_backend::UNREACHABLE_HOP;
use tg_core::{CsrGraph, Error, Result};
use wgpu::util::DeviceExt;

impl GpuCsrHandle {
    /// Execute lock-free Pull BFS frontier expansion on cached VRAM CSC (`*_gpu_wgpu`).
    pub fn bfs_gpu_wgpu(&self, source: u32) -> Result<Vec<u32>> {
        let n = self.num_nodes;
        if (source as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "BFS source {} >= num_nodes {}",
                source, n
            )));
        }
        let _workspace = (n > 1 && self.num_edges > 0)
            .then(|| self.frontier_quota("bfs", 2, false))
            .transpose()?;
        let mut init_dist = tg_core::workspace::staging::filled(n, UNREACHABLE_HOP)?;
        init_dist[source as usize] = 0;
        if n <= 1 || self.num_edges == 0 {
            return Ok(init_dist);
        }

        let device = &self.ctx.device;
        let queue = &self.ctx.queue;
        let dist_bytes = (n * std::mem::size_of::<u32>()) as u64;
        let hub_count = self.csc_hub_count;

        let mut buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bfs_dist_a"),
            contents: bytemuck::cast_slice(&init_dist),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let mut buf_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bfs_dist_b"),
            size: dist_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let flag_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bfs_flag_stage"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        for depth in 0..(n as u32) {
            let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bfs_flag"),
                contents: bytemuck::bytes_of(&0_u32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let params = FrontierParams {
                num_nodes: n as u32,
                cur_depth: depth,
                hub_count,
                split_hubs: u32::from(hub_count > 0),
            };
            let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bfs_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bfs_bg"),
                layout: &self.bfs_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.csc_indptr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.csc_srcs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buf_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: buf_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: flag_buf.as_entire_binding(),
                    },
                ],
            });

            let hub_bg_opt = if hub_count > 0 {
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bfs_hub_bg"),
                    layout: &self.bfs_hub_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: param_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.csc_indptr_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.csc_srcs_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: buf_a.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: buf_b.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: flag_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: self.csc_hub_vids_buf.as_entire_binding(),
                        },
                    ],
                }))
            } else {
                None
            };

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bfs_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bfs_pass"),
                    timestamp_writes: None,
                });
                let (wx, wy) = dispatch_threads_2d(n, 64);
                cpass.set_pipeline(&self.bfs_pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);

                if let Some(ref hub_bg) = hub_bg_opt {
                    let (hx, hy) = dispatch_workgroups_2d(hub_count);
                    cpass.set_pipeline(&self.bfs_hub_pipeline);
                    cpass.set_bind_group(0, hub_bg, &[]);
                    cpass.dispatch_workgroups(hx, hy, 1);
                }
            }
            enc.copy_buffer_to_buffer(&flag_buf, 0, &flag_stage, 0, 4);
            queue.submit(Some(enc.finish()));

            std::mem::swap(&mut buf_a, &mut buf_b);
            let changed = read_back_u32(device, &flag_stage)?;
            if changed.first().copied().unwrap_or(0) == 0 {
                break;
            }
        }

        let out_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bfs_out_stage"),
            size: dist_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bfs_copy_out"),
        });
        enc.copy_buffer_to_buffer(&buf_a, 0, &out_stage, 0, dist_bytes);
        queue.submit(Some(enc.finish()));
        read_back_u32(device, &out_stage)
    }

    /// Execute parallel Pull SSSP relaxation on cached VRAM CSC (`*_gpu_wgpu`).
    pub fn sssp_gpu_wgpu(&self, graph: &CsrGraph, source: u32) -> Result<Vec<f32>> {
        let n = self.num_nodes;
        if (source as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "SSSP source {} >= num_nodes {}",
                source, n
            )));
        }
        for &w in &graph.weights {
            if w < 0.0 || !w.is_finite() {
                return Err(Error::InvalidArgument(
                    "SSSP requires finite non-negative edge weights".into(),
                ));
            }
        }
        let _workspace = (n > 1 && self.num_edges > 0)
            .then(|| self.frontier_quota("sssp", 2, true))
            .transpose()?;
        let mut init_dist = tg_core::workspace::staging::filled(n, f32::INFINITY)?;
        init_dist[source as usize] = 0.0;
        if n <= 1 || self.num_edges == 0 {
            return Ok(init_dist);
        }

        let device = &self.ctx.device;
        let queue = &self.ctx.queue;
        let dist_bytes = (n * std::mem::size_of::<f32>()) as u64;
        let hub_count = self.csc_hub_count;

        let mut buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sssp_dist_a"),
            contents: bytemuck::cast_slice(&init_dist),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let mut buf_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sssp_dist_b"),
            size: dist_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let flag_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sssp_flag_stage"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params = FrontierParams {
            num_nodes: n as u32,
            cur_depth: 0,
            hub_count,
            split_hubs: u32::from(hub_count > 0),
        };
        let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sssp_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        for _step in 0..n {
            let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sssp_flag"),
                contents: bytemuck::bytes_of(&0_u32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sssp_bg"),
                layout: &self.sssp_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.csc_indptr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.csc_srcs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.csc_raw_w_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: buf_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: buf_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: flag_buf.as_entire_binding(),
                    },
                ],
            });

            let hub_bg_opt = if hub_count > 0 {
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sssp_hub_bg"),
                    layout: &self.sssp_hub_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: param_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.csc_indptr_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.csc_srcs_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.csc_raw_w_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: buf_a.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: buf_b.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: flag_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: self.csc_hub_vids_buf.as_entire_binding(),
                        },
                    ],
                }))
            } else {
                None
            };

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sssp_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sssp_pass"),
                    timestamp_writes: None,
                });
                let (wx, wy) = dispatch_threads_2d(n, 64);
                cpass.set_pipeline(&self.sssp_pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);

                if let Some(ref hub_bg) = hub_bg_opt {
                    let (hx, hy) = dispatch_workgroups_2d(hub_count);
                    cpass.set_pipeline(&self.sssp_hub_pipeline);
                    cpass.set_bind_group(0, hub_bg, &[]);
                    cpass.dispatch_workgroups(hx, hy, 1);
                }
            }
            enc.copy_buffer_to_buffer(&flag_buf, 0, &flag_stage, 0, 4);
            queue.submit(Some(enc.finish()));

            std::mem::swap(&mut buf_a, &mut buf_b);
            let changed = read_back_u32(device, &flag_stage)?;
            if changed.first().copied().unwrap_or(0) == 0 {
                break;
            }
        }

        let out_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sssp_out_stage"),
            size: dist_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sssp_copy_out"),
        });
        enc.copy_buffer_to_buffer(&buf_a, 0, &out_stage, 0, dist_bytes);
        queue.submit(Some(enc.finish()));
        read_back_f32(device, &out_stage)
    }

    /// Execute Shiloach-Vishkin Hook & Pointer-Jumping Weakly Connected Components on GPU (`*_gpu_wgpu`).
    pub fn wcc_gpu_wgpu(&self) -> Result<Vec<u32>> {
        let n = self.num_nodes;
        if n == 0 {
            return Ok(Default::default());
        }
        let _workspace = (self.num_edges > 0)
            .then(|| self.frontier_quota("wcc", 1, true))
            .transpose()?;
        let init_parents: Vec<u32> = tg_core::workspace::staging::map(0..n as u32)?;
        if self.num_edges == 0 {
            return Ok(init_parents);
        }

        let device = &self.ctx.device;
        let queue = &self.ctx.queue;
        let byte_len = (n * std::mem::size_of::<u32>()) as u64;

        let parents_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sv_parents"),
            contents: bytemuck::cast_slice(&init_parents),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        drop(init_parents);
        let params = FrontierParams {
            num_nodes: n as u32,
            cur_depth: 0,
            hub_count: 0,
            split_hubs: 0,
        };
        let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sv_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let flag_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sv_flag_stage"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let jump_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sv_jump_bg"),
            layout: &self.sv_jump_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: parents_buf.as_entire_binding(),
                },
            ],
        });

        let (wx, wy) = dispatch_threads_2d(n, 64);
        let jump_rounds = ((n as f32).log2().ceil() as usize).max(2);

        // Every successful hook strictly lowers a parent. An iteration cap can silently split a component.
        loop {
            let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sv_flag"),
                contents: bytemuck::bytes_of(&0_u32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let hook_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sv_hook_bg"),
                layout: &self.sv_hook_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.csr_indptr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.csr_indices_buf.as_entire_binding(),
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
                label: Some("sv_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sv_hook_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.sv_hook_pipeline);
                cpass.set_bind_group(0, &hook_bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);
                cpass.set_pipeline(&self.sv_jump_pipeline);
                cpass.set_bind_group(0, &jump_bg, &[]);
                for _ in 0..jump_rounds {
                    cpass.dispatch_workgroups(wx, wy, 1);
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
            label: Some("sv_out_stage"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sv_copy_out"),
        });
        enc.copy_buffer_to_buffer(&parents_buf, 0, &out_stage, 0, byte_len);
        queue.submit(Some(enc.finish()));

        let mut parents = read_back_u32(device, &out_stage)?;
        tg_backend::wcc::compact(&mut parents, &Default::default())?;
        Ok(parents)
    }
}
