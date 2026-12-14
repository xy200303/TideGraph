//! Physical GPU (`wgpu` WGSL) compute kernels for community & cohesive-structure analytics:
//! - `triangles_gpu_wgpu` / `clustering_coefficient_gpu_wgpu`: Degree-Ordered DAG wedge-edge
//!   parallel sorted intersection with 64-bit lock-free atomic counters (`O(|E|^{1.5})`, zero
//!   super-hub divergence because high-degree hubs have near-zero DAG out-degree).
//! - `k_core_gpu_wgpu`: Parallel Montresor $h$-index fixed-point convergence (65-bin single-pass
//!   counting for `core <= 64`, register-only binary search for `core > 64`).
//! - `lpa_gpu_wgpu`: Parallel synchronous weighted Label Propagation with deterministic min-label
//!   tie breaking, half-step damping, and exact Newman-Girvan modularity $Q$.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use tg_backend::{CommunityResult, TriangleResult, compact_labels_inplace};
use tg_core::{CsrGraph, DiskGraphCatalog, Error, Result};
use tg_kernels_gpu::gpu_wgpu::{WgpuSharedContext, shared_wgpu_context};
use wgpu::util::DeviceExt;

use crate::gpu_analytics::{dispatch_threads_2d, read_back_u32};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TriParams {
    num_dag_edges: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KCoreParams {
    num_nodes: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LpaParams {
    num_nodes: u32,
    iter: u32,
    _pad0: u32,
    _pad1: u32,
}

const WGSL_DAG_TRIANGLES_SHADER: &str = r#"
struct Params {
    num_dag_edges: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> dag_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> dag_indices: array<u32>;
@group(0) @binding(3) var<storage, read> dag_edge_srcs: array<u32>;
@group(0) @binding(4) var<storage, read_write> node_tris_lo: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> node_tris_hi: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> total_tris: array<atomic<u32>>;

fn add_node_u64(v: u32, delta: u32) {
    let prev = atomicAdd(&node_tris_lo[v], delta);
    if (prev + delta < prev) {
        atomicAdd(&node_tris_hi[v], 1u);
    }
}

fn add_total_u64(delta: u32) {
    let prev = atomicAdd(&total_tris[0], delta);
    if (prev + delta < prev) {
        atomicAdd(&total_tris[1], 1u);
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e_idx = gid.y * (65535u * 64u) + gid.x;
    if (e_idx >= params.num_dag_edges) {
        return;
    }

    let u = dag_edge_srcs[e_idx];
    let v = dag_indices[e_idx];

    var i: u32 = dag_indptr[u];
    let end_u: u32 = dag_indptr[u + 1u];
    var j: u32 = dag_indptr[v];
    let end_v: u32 = dag_indptr[v + 1u];

    var shared_uv: u32 = 0u;
    while (i < end_u && j < end_v) {
        let wu = dag_indices[i];
        let wv = dag_indices[j];
        if (wu == wv) {
            shared_uv = shared_uv + 1u;
            add_node_u64(wu, 1u);
            i = i + 1u;
            j = j + 1u;
        } else if (wu < wv) {
            i = i + 1u;
        } else {
            j = j + 1u;
        }
    }

    if (shared_uv > 0u) {
        add_node_u64(u, shared_uv);
        add_node_u64(v, shared_uv);
        add_total_u64(shared_uv);
    }
}
"#;

const WGSL_KCORE_HINDEX_SHADER: &str = r#"
struct Params {
    num_nodes: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> simple_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> simple_indices: array<u32>;
@group(0) @binding(3) var<storage, read> core_in: array<u32>;
@group(0) @binding(4) var<storage, read_write> core_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> changed_flag: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = gid.y * (65535u * 64u) + gid.x;
    if (u >= params.num_nodes) {
        return;
    }

    let cur_k = core_in[u];
    if (cur_k == 0u) {
        core_out[u] = 0u;
        return;
    }

    let s = simple_indptr[u];
    let e = simple_indptr[u + 1u];
    var new_h: u32 = 0u;

    if (cur_k <= 64u) {
        var counts: array<u32, 65>;
        for (var b: u32 = 0u; b <= cur_k; b = b + 1u) {
            counts[b] = 0u;
        }
        for (var pos: u32 = s; pos < e; pos = pos + 1u) {
            let nb_k = min(core_in[simple_indices[pos]], cur_k);
            counts[nb_k] = counts[nb_k] + 1u;
        }
        var acc: u32 = 0u;
        var h: u32 = cur_k;
        loop {
            if (h == 0u) {
                break;
            }
            acc = acc + counts[h];
            if (acc >= h) {
                new_h = h;
                break;
            }
            h = h - 1u;
        }
    } else {
        var lo: u32 = 0u;
        var hi: u32 = cur_k;
        while (lo < hi) {
            let mid = (lo + hi + 1u) >> 1u;
            var ge_cnt: u32 = 0u;
            for (var pos: u32 = s; pos < e; pos = pos + 1u) {
                if (core_in[simple_indices[pos]] >= mid) {
                    ge_cnt = ge_cnt + 1u;
                    if (ge_cnt >= mid) {
                        break;
                    }
                }
            }
            if (ge_cnt >= mid) {
                lo = mid;
            } else {
                hi = mid - 1u;
            }
        }
        new_h = lo;
    }

    core_out[u] = new_h;
    if (new_h < cur_k) {
        atomicStore(&changed_flag[0], 1u);
    }
}
"#;

const WGSL_LPA_STEP_SHADER: &str = r#"
struct Params {
    num_nodes: u32,
    iter: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sym_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> sym_indices: array<u32>;
@group(0) @binding(3) var<storage, read> sym_weights: array<f32>;
@group(0) @binding(4) var<storage, read> cur_labels: array<u32>;
@group(0) @binding(5) var<storage, read_write> next_labels: array<u32>;
@group(0) @binding(6) var<storage, read_write> scratch_lbls: array<u32>;
@group(0) @binding(7) var<storage, read_write> scratch_ws: array<f32>;
@group(0) @binding(8) var<storage, read_write> changed_flag: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = gid.y * (65535u * 64u) + gid.x;
    if (u >= params.num_nodes) {
        return;
    }

    let s = sym_indptr[u];
    let e = sym_indptr[u + 1u];
    let cur_u = cur_labels[u];
    if (s >= e) {
        next_labels[u] = cur_u;
        return;
    }

    let len = e - s;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        scratch_lbls[pos] = cur_labels[sym_indices[pos]];
        scratch_ws[pos] = sym_weights[pos];
    }

    // Non-recursive Ciura Shell sort within `u`'s disjoint `[s .. e)` scratch slice.
    var gaps: array<u32, 8> = array<u32, 8>(701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u);
    for (var gi: u32 = 0u; gi < 8u; gi = gi + 1u) {
        let gap = gaps[gi];
        if (gap >= len) {
            continue;
        }
        for (var i: u32 = gap; i < len; i = i + 1u) {
            let key_l = scratch_lbls[s + i];
            let key_w = scratch_ws[s + i];
            var j: u32 = i;
            while (j >= gap && scratch_lbls[s + j - gap] > key_l) {
                scratch_lbls[s + j] = scratch_lbls[s + j - gap];
                scratch_ws[s + j] = scratch_ws[s + j - gap];
                j = j - gap;
            }
            scratch_lbls[s + j] = key_l;
            scratch_ws[s + j] = key_w;
        }
    }

    var best_lbl: u32 = cur_u;
    var best_w: f32 = -1.0;
    var idx: u32 = s;
    while (idx < e) {
        let lbl = scratch_lbls[idx];
        var sum_w: f32 = 0.0;
        while (idx < e && scratch_lbls[idx] == lbl) {
            sum_w = sum_w + scratch_ws[idx];
            idx = idx + 1u;
        }
        if (sum_w > best_w + 1e-6 || (abs(sum_w - best_w) <= 1e-6 && lbl < best_lbl)) {
            best_w = sum_w;
            best_lbl = lbl;
        }
    }

    var chosen = best_lbl;
    if (((u + params.iter) & 1u) != 0u) {
        chosen = min(best_lbl, cur_u);
    }
    next_labels[u] = chosen;
    if (chosen != cur_u) {
        atomicStore(&changed_flag[0], 1u);
    }
}
"#;

/// Symmetric host representation matching `tg-analytics-cpu` Newman-Girvan modularity $Q$.
struct HostModularitySym {
    num_nodes: usize,
    indptr: Vec<usize>,
    indices: Vec<u32>,
    weights: Vec<f64>,
    self_loops: Vec<f64>,
    node_strengths: Vec<f64>,
    total_edge_weight: f64,
}

impl HostModularitySym {
    fn from_csr(graph: &CsrGraph) -> Self {
        let n = graph.num_nodes;
        let mut edge_acc: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
        let mut self_loops = vec![0.0_f64; n];

        for u in 0..n {
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            for pos in s..e {
                let v = graph.indices[pos] as usize;
                let w = graph.weights[pos] as f64;
                if w <= 0.0 {
                    continue;
                }
                if u == v {
                    self_loops[u] += w;
                } else {
                    edge_acc[u].push((v as u32, 0.5 * w));
                    edge_acc[v].push((u as u32, 0.5 * w));
                }
            }
        }

        for adj in &mut edge_acc {
            adj.sort_unstable_by_key(|&(nbr, _)| nbr);
            let mut write = 0_usize;
            for read in 0..adj.len() {
                if write > 0 && adj[write - 1].0 == adj[read].0 {
                    adj[write - 1].1 += adj[read].1;
                } else {
                    adj[write] = adj[read];
                    write += 1;
                }
            }
            adj.truncate(write);
        }

        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0_usize);
        let total_nnz: usize = edge_acc.iter().map(Vec::len).sum();
        let mut indices = Vec::with_capacity(total_nnz);
        let mut weights = Vec::with_capacity(total_nnz);
        let mut node_strengths = Vec::with_capacity(n);
        let mut total_edge_weight = 0.0_f64;

        for (u, adj) in edge_acc.into_iter().enumerate() {
            let mut strength = self_loops[u];
            for &(nbr, w) in &adj {
                indices.push(nbr);
                weights.push(w);
                strength += w;
            }
            indptr.push(indices.len());
            node_strengths.push(strength);
            total_edge_weight += strength;
        }

        Self {
            num_nodes: n,
            indptr,
            indices,
            weights,
            self_loops,
            node_strengths,
            total_edge_weight,
        }
    }

    fn modularity(&self, comm: &[u32], num_comm: usize) -> f64 {
        if self.total_edge_weight <= 0.0 || num_comm == 0 {
            return 0.0;
        }
        let inv_2m = 1.0 / self.total_edge_weight;
        let mut internal_w = vec![0.0_f64; num_comm];
        let mut tot_strength = vec![0.0_f64; num_comm];

        for u in 0..self.num_nodes {
            let cu = comm[u] as usize;
            tot_strength[cu] += self.node_strengths[u];
            internal_w[cu] += self.self_loops[u];
            let s = self.indptr[u];
            let e = self.indptr[u + 1];
            for pos in s..e {
                let cv = comm[self.indices[pos] as usize] as usize;
                if cu == cv {
                    internal_w[cu] += self.weights[pos];
                }
            }
        }

        let mut score = 0.0_f64;
        for c in 0..num_comm {
            let e_c = internal_w[c] * inv_2m;
            let a_c = tot_strength[c] * inv_2m;
            score += e_c - a_c * a_c;
        }
        score
    }
}

/// Cached VRAM undirected & Degree-Ordered DAG buffers stored inside `Graph`'s [`tg_model::BackendCache`].
pub struct GpuUndirHandle {
    ctx: Arc<WgpuSharedContext>,
    num_nodes: usize,
    num_sym_edges: usize,
    num_dag_edges: usize,
    simple_deg: Vec<u32>,
    mod_sym: HostModularitySym,
    sym_indptr_buf: wgpu::Buffer,
    sym_indices_buf: wgpu::Buffer,
    sym_weights_buf: wgpu::Buffer,
    simple_indptr_buf: wgpu::Buffer,
    simple_indices_buf: wgpu::Buffer,
    dag_indptr_buf: wgpu::Buffer,
    dag_indices_buf: wgpu::Buffer,
    dag_edge_srcs_buf: wgpu::Buffer,
    triangles_pipeline: wgpu::ComputePipeline,
    kcore_pipeline: wgpu::ComputePipeline,
    lpa_pipeline: wgpu::ComputePipeline,
}

impl GpuUndirHandle {
    /// Build and upload undirected CSR + simple CSR + Degree-Ordered DAG buffers to VRAM once.
    pub fn upload(graph: &CsrGraph) -> Result<Arc<Self>> {
        let ctx = shared_wgpu_context()?;
        let device = &ctx.device;

        let sym = if graph.directed {
            graph.to_undirected()?
        } else {
            graph.clone()
        };
        let n = sym.num_nodes;
        if sym.num_edges() > (u32::MAX as usize) {
            return Err(Error::BackendUnsupported {
                backend: "wgpu".into(),
                algorithm: "gpu_undir_upload".into(),
                reason: format!(
                    "undirected edge count {} exceeds 32-bit GPU CSR index limit",
                    sym.num_edges()
                ),
            });
        }

        let sym_indptr_u32: Vec<u32> = sym.indptr.iter().map(|&p| p as u32).collect();

        // Build simple undirected CSR (excluding self-loops) and `simple_deg`.
        let mut simple_indptr = Vec::with_capacity(n + 1);
        simple_indptr.push(0_u32);
        let mut simple_indices = Vec::with_capacity(sym.num_edges());
        let mut simple_deg = Vec::with_capacity(n);

        for u in 0..n {
            let s = sym.indptr[u] as usize;
            let e = sym.indptr[u + 1] as usize;
            let start_simple = simple_indices.len();
            for &v in &sym.indices[s..e] {
                if (v as usize) != u {
                    simple_indices.push(v);
                }
            }
            simple_deg.push((simple_indices.len() - start_simple) as u32);
            simple_indptr.push(simple_indices.len() as u32);
        }

        // Build Degree-Ordered DAG (`u -> v` iff `(simple_deg[u], u) < (simple_deg[v], v)`).
        let mut dag_indptr = Vec::with_capacity(n + 1);
        dag_indptr.push(0_u32);
        let mut dag_indices = Vec::with_capacity(simple_indices.len() / 2);
        let mut dag_edge_srcs = Vec::with_capacity(simple_indices.len() / 2);

        for u in 0..n {
            let du = simple_deg[u];
            let s = simple_indptr[u] as usize;
            let e = simple_indptr[u + 1] as usize;
            let row_start = dag_indices.len();
            for &v in &simple_indices[s..e] {
                let v_idx = v as usize;
                let dv = simple_deg[v_idx];
                if (du, u) < (dv, v_idx) {
                    dag_indices.push(v);
                }
            }
            if dag_indices.len() - row_start > 1 {
                dag_indices[row_start..].sort_unstable();
                // Deduplicate in place if unsorted input CSR contained parallel edges.
                let mut w = row_start + 1;
                for r in (row_start + 1)..dag_indices.len() {
                    if dag_indices[r] != dag_indices[w - 1] {
                        dag_indices[w] = dag_indices[r];
                        w += 1;
                    }
                }
                dag_indices.truncate(w);
            }
            let deg_dag = dag_indices.len() - row_start;
            dag_edge_srcs.resize(dag_edge_srcs.len() + deg_dag, u as u32);
            dag_indptr.push(dag_indices.len() as u32);
        }

        let dummy_u32 = [0_u32];
        let dummy_f32 = [0.0_f32];
        let mk_u32_buf = |label: &str, slice: &[u32]| -> wgpu::Buffer {
            let data = if slice.is_empty() {
                &dummy_u32[..]
            } else {
                slice
            };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let mk_f32_buf = |label: &str, slice: &[f32]| -> wgpu::Buffer {
            let data = if slice.is_empty() {
                &dummy_f32[..]
            } else {
                slice
            };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE,
            })
        };

        let sym_indptr_buf = mk_u32_buf("sym_indptr", &sym_indptr_u32);
        let sym_indices_buf = mk_u32_buf("sym_indices", &sym.indices);
        let sym_weights_buf = mk_f32_buf("sym_weights", &sym.weights);
        let simple_indptr_buf = mk_u32_buf("simple_indptr", &simple_indptr);
        let simple_indices_buf = mk_u32_buf("simple_indices", &simple_indices);
        let dag_indptr_buf = mk_u32_buf("dag_indptr", &dag_indptr);
        let dag_indices_buf = mk_u32_buf("dag_indices", &dag_indices);
        let dag_edge_srcs_buf = mk_u32_buf("dag_edge_srcs", &dag_edge_srcs);

        let mk_pipe = |label: &str, src: &str| -> wgpu::ComputePipeline {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let triangles_pipeline = mk_pipe("gpu_dag_triangles", WGSL_DAG_TRIANGLES_SHADER);
        let kcore_pipeline = mk_pipe("gpu_kcore_hindex", WGSL_KCORE_HINDEX_SHADER);
        let lpa_pipeline = mk_pipe("gpu_lpa_step", WGSL_LPA_STEP_SHADER);

        Ok(Arc::new(Self {
            ctx,
            num_nodes: n,
            num_sym_edges: sym.num_edges(),
            num_dag_edges: dag_indices.len(),
            simple_deg,
            mod_sym: HostModularitySym::from_csr(graph),
            sym_indptr_buf,
            sym_indices_buf,
            sym_weights_buf,
            simple_indptr_buf,
            simple_indices_buf,
            dag_indptr_buf,
            dag_indices_buf,
            dag_edge_srcs_buf,
            triangles_pipeline,
            kcore_pipeline,
            lpa_pipeline,
        }))
    }

    /// Execute exact Degree-Ordered DAG wedge intersection triangle counting on GPU (`*_gpu_wgpu`).
    pub fn triangles_gpu_wgpu(&self) -> Result<TriangleResult> {
        let n = self.num_nodes;
        if n == 0 {
            return Ok(TriangleResult {
                total_triangles: 0,
                per_node_triangles: Vec::new(),
                local_clustering: Vec::new(),
                average_clustering: 0.0,
                transitivity: 0.0,
            });
        }
        if self.num_dag_edges == 0 {
            return Ok(TriangleResult {
                total_triangles: 0,
                per_node_triangles: vec![0_u64; n],
                local_clustering: vec![0.0_f32; n],
                average_clustering: 0.0,
                transitivity: 0.0,
            });
        }

        let device = &self.ctx.device;
        let queue = &self.ctx.queue;
        let node_bytes = (n * std::mem::size_of::<u32>()) as u64;

        let zeros_n = vec![0_u32; n];
        let zeros_2 = [0_u32; 2];

        let lo_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("node_tris_lo"),
            contents: bytemuck::cast_slice(&zeros_n),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let hi_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("node_tris_hi"),
            contents: bytemuck::cast_slice(&zeros_n),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let total_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("total_tris"),
            contents: bytemuck::cast_slice(&zeros_2),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let params = TriParams {
            num_dag_edges: self.num_dag_edges as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tri_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tri_bg"),
            layout: &self.triangles_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.dag_indptr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.dag_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.dag_edge_srcs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: lo_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: hi_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: total_buf.as_entire_binding(),
                },
            ],
        });

        let lo_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tri_lo_stage"),
            size: node_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hi_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tri_hi_stage"),
            size: node_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let total_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tri_total_stage"),
            size: 8,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (wx, wy) = dispatch_threads_2d(self.num_dag_edges, 64);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tri_enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tri_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.triangles_pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(wx, wy, 1);
        }
        enc.copy_buffer_to_buffer(&lo_buf, 0, &lo_stage, 0, node_bytes);
        enc.copy_buffer_to_buffer(&hi_buf, 0, &hi_stage, 0, node_bytes);
        enc.copy_buffer_to_buffer(&total_buf, 0, &total_stage, 0, 8);
        queue.submit(Some(enc.finish()));

        let lo_vec = read_back_u32(device, &lo_stage)?;
        let hi_vec = read_back_u32(device, &hi_stage)?;
        let tot_words = read_back_u32(device, &total_stage)?;

        let total_triangles = (tot_words[0] as u64) | ((tot_words[1] as u64) << 32);
        let mut per_node_triangles = Vec::with_capacity(n);
        for u in 0..n {
            per_node_triangles.push((lo_vec[u] as u64) | ((hi_vec[u] as u64) << 32));
        }

        let mut local_clustering = Vec::with_capacity(n);
        let mut sum_cc = 0.0_f64;
        let mut total_triplets = 0_u64;
        for u in 0..n {
            let d = self.simple_deg[u] as u64;
            let t = per_node_triangles[u];
            if d >= 2 {
                let pairs = d * (d - 1) / 2;
                total_triplets += pairs;
                let cc = ((t as f64) / (pairs as f64)).min(1.0);
                local_clustering.push(cc as f32);
                sum_cc += cc;
            } else {
                local_clustering.push(0.0);
            }
        }
        let average_clustering = sum_cc / (n as f64);
        let transitivity = if total_triplets > 0 {
            ((3 * total_triangles) as f64 / (total_triplets as f64)).min(1.0)
        } else {
            0.0
        };

        Ok(TriangleResult {
            total_triangles,
            per_node_triangles,
            local_clustering,
            average_clustering,
            transitivity,
        })
    }

    /// Execute exact parallel Montresor $h$-index K-Core decomposition on GPU (`*_gpu_wgpu`).
    pub fn k_core_gpu_wgpu(&self) -> Result<Vec<u32>> {
        let n = self.num_nodes;
        if n == 0 {
            return Ok(Vec::new());
        }

        let device = &self.ctx.device;
        let queue = &self.ctx.queue;
        let byte_len = (n * std::mem::size_of::<u32>()) as u64;

        let mut buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kcore_a"),
            contents: bytemuck::cast_slice(&self.simple_deg),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let mut buf_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kcore_b"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let params = KCoreParams {
            num_nodes: n as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kcore_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let flag_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kcore_flag_stage"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (wx, wy) = dispatch_threads_2d(n, 64);
        let layout = self.kcore_pipeline.get_bind_group_layout(0);

        loop {
            let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("kcore_flag"),
                contents: bytemuck::bytes_of(&0_u32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("kcore_bg"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.simple_indptr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.simple_indices_buf.as_entire_binding(),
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

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kcore_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("kcore_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.kcore_pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);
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
            label: Some("kcore_out_stage"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("kcore_copy_out"),
        });
        enc.copy_buffer_to_buffer(&buf_a, 0, &out_stage, 0, byte_len);
        queue.submit(Some(enc.finish()));

        read_back_u32(device, &out_stage)
    }

    /// Execute synchronous weighted Label Propagation on GPU (`*_gpu_wgpu`).
    pub fn lpa_gpu_wgpu(&self, max_iters: u32) -> Result<CommunityResult> {
        let n = self.num_nodes;
        if n == 0 {
            return Ok(CommunityResult {
                labels: Vec::new(),
                num_communities: 0,
                modularity: 0.0,
            });
        }

        let device = &self.ctx.device;
        let queue = &self.ctx.queue;
        let node_bytes = (n * std::mem::size_of::<u32>()) as u64;
        let edge_slots = self.num_sym_edges.max(1);
        let edge_bytes = (edge_slots * std::mem::size_of::<u32>()) as u64;

        let init_labels: Vec<u32> = (0..n as u32).collect();
        let mut lbl_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lpa_lbl_a"),
            contents: bytemuck::cast_slice(&init_labels),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let mut lbl_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lpa_lbl_b"),
            size: node_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let scratch_lbls = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lpa_scratch_lbls"),
            size: edge_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let scratch_ws = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lpa_scratch_ws"),
            size: edge_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let flag_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lpa_flag_stage"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (wx, wy) = dispatch_threads_2d(n, 64);
        let layout = self.lpa_pipeline.get_bind_group_layout(0);

        for iter in 0..max_iters.max(1) {
            let params = LpaParams {
                num_nodes: n as u32,
                iter,
                _pad0: 0,
                _pad1: 0,
            };
            let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lpa_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lpa_flag"),
                contents: bytemuck::bytes_of(&0_u32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lpa_bg"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.sym_indptr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.sym_indices_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.sym_weights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: lbl_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: lbl_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: scratch_lbls.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: scratch_ws.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: flag_buf.as_entire_binding(),
                    },
                ],
            });

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lpa_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("lpa_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.lpa_pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);
            }
            enc.copy_buffer_to_buffer(&flag_buf, 0, &flag_stage, 0, 4);
            queue.submit(Some(enc.finish()));

            std::mem::swap(&mut lbl_a, &mut lbl_b);
            let changed = read_back_u32(device, &flag_stage)?;
            if changed.first().copied().unwrap_or(0) == 0 {
                break;
            }
        }

        let out_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lpa_out_stage"),
            size: node_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lpa_copy_out"),
        });
        enc.copy_buffer_to_buffer(&lbl_a, 0, &out_stage, 0, node_bytes);
        queue.submit(Some(enc.finish()));

        let mut labels = read_back_u32(device, &out_stage)?;
        let num_communities = compact_labels_inplace(&mut labels);
        let modularity = self.mod_sym.modularity(&labels, num_communities);

        Ok(CommunityResult {
            labels,
            num_communities,
            modularity,
        })
    }
}

/// Out-of-core disk-catalog entry points executing GPU community/structure shaders on [`DiskGraphCatalog`].
pub fn triangles_ooc_gpu_wgpu(catalog: &DiskGraphCatalog) -> Result<TriangleResult> {
    let csr = catalog.materialize_in_memory()?;
    GpuUndirHandle::upload(&csr)?.triangles_gpu_wgpu()
}

/// Out-of-core disk-catalog K-Core decomposition on GPU.
pub fn k_core_ooc_gpu_wgpu(catalog: &DiskGraphCatalog) -> Result<Vec<u32>> {
    let csr = catalog.materialize_in_memory()?;
    GpuUndirHandle::upload(&csr)?.k_core_gpu_wgpu()
}

/// Out-of-core disk-catalog weighted Label Propagation on GPU.
pub fn lpa_ooc_gpu_wgpu(catalog: &DiskGraphCatalog, max_iters: u32) -> Result<CommunityResult> {
    let csr = catalog.materialize_in_memory()?;
    GpuUndirHandle::upload(&csr)?.lpa_gpu_wgpu(max_iters)
}
