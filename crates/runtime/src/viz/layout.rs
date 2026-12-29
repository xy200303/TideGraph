//! Standalone CPU 2D Barnes-Hut ForceAtlas2 layout (`compute_layout_forceatlas2`) and spiral seeding.

use super::GOLDEN_ANGLE_RAD;
use crate::graph_handle::Graph;
use ahash::AHashMap;
use rayon::prelude::*;
use std::f32::consts::TAU;
use tg_core::{Error, Result};

const BH_MAX_DEPTH: usize = 14;
const BH_THETA_SQ: f32 = 0.5625;

/// Precomputed 2D coordinates (`[-1.0, 1.0]`) produced by [`Graph::layout_forceatlas2`].
#[derive(Debug, Clone)]
pub struct Layout2D {
    /// Horizontal coordinates (`length == num_nodes`).
    pub x: Vec<f32>,
    /// Vertical coordinates (`length == num_nodes`).
    pub y: Vec<f32>,
}

#[derive(Clone, Copy, Default)]
struct BhNode {
    com_x: f32,
    com_y: f32,
    mass: f32,
    half_size: f32,
    mid_x: f32,
    mid_y: f32,
    children: [u32; 4],
    leaf_vertex: i32,
    depth: u8,
}

impl BhNode {
    fn new_region(mid_x: f32, mid_y: f32, half_size: f32, depth: u8) -> Self {
        Self {
            com_x: 0.0,
            com_y: 0.0,
            mass: 0.0,
            half_size,
            mid_x,
            mid_y,
            children: [0; 4],
            leaf_vertex: -1,
            depth,
        }
    }
}

#[inline]
fn quadrant_index(px: f32, py: f32, mid_x: f32, mid_y: f32) -> usize {
    let east = usize::from(px >= mid_x);
    let north = usize::from(py >= mid_y);
    (north << 1) | east
}

#[inline]
fn child_center(mid_x: f32, mid_y: f32, child_half: f32, q: usize) -> (f32, f32) {
    let cx = if (q & 1) != 0 {
        mid_x + child_half
    } else {
        mid_x - child_half
    };
    let cy = if (q & 2) != 0 {
        mid_y + child_half
    } else {
        mid_y - child_half
    };
    (cx, cy)
}

#[allow(clippy::too_many_arguments)]
fn insert_bh_point(
    arena: &mut Vec<BhNode>,
    mut node_idx: usize,
    v_id: usize,
    px: f32,
    py: f32,
    pmass: f32,
    xs: &[f32],
    ys: &[f32],
    masses: &[f32],
) {
    loop {
        let cur = arena[node_idx];
        let new_mass = cur.mass + pmass;
        if new_mass > 0.0 {
            arena[node_idx].com_x = (cur.com_x * cur.mass + px * pmass) / new_mass;
            arena[node_idx].com_y = (cur.com_y * cur.mass + py * pmass) / new_mass;
        }
        arena[node_idx].mass = new_mass;

        if cur.leaf_vertex == -1 {
            arena[node_idx].leaf_vertex = v_id as i32;
            return;
        }
        if (cur.depth as usize) >= BH_MAX_DEPTH || cur.half_size <= 1e-6 {
            return;
        }
        if cur.leaf_vertex >= 0 {
            let old_v = cur.leaf_vertex as usize;
            arena[node_idx].leaf_vertex = -2;
            let ox = xs[old_v];
            let oy = ys[old_v];
            let om = masses[old_v];
            let q_old = quadrant_index(ox, oy, cur.mid_x, cur.mid_y);
            let child_half = cur.half_size * 0.5;
            let (cmx, cmy) = child_center(cur.mid_x, cur.mid_y, child_half, q_old);
            let new_child_idx = arena.len();
            let mut child = BhNode::new_region(cmx, cmy, child_half, cur.depth + 1);
            child.com_x = ox;
            child.com_y = oy;
            child.mass = om;
            child.leaf_vertex = old_v as i32;
            arena.push(child);
            arena[node_idx].children[q_old] = new_child_idx as u32;
        }

        let q = quadrant_index(px, py, cur.mid_x, cur.mid_y);
        let existing_child = arena[node_idx].children[q];
        if existing_child != 0 {
            node_idx = existing_child as usize;
        } else {
            let child_half = cur.half_size * 0.5;
            let (cmx, cmy) = child_center(cur.mid_x, cur.mid_y, child_half, q);
            let new_child_idx = arena.len();
            let mut child = BhNode::new_region(cmx, cmy, child_half, cur.depth + 1);
            child.com_x = px;
            child.com_y = py;
            child.mass = pmass;
            child.leaf_vertex = v_id as i32;
            arena.push(child);
            arena[node_idx].children[q] = new_child_idx as u32;
            return;
        }
    }
}

#[inline]
fn eval_bh_repulsion(
    arena: &[BhNode],
    v_id: usize,
    px: f32,
    py: f32,
    pmass: f32,
    k_rep: f32,
) -> (f32, f32) {
    if arena.is_empty() {
        return (0.0, 0.0);
    }
    let mut fx = 0.0_f32;
    let mut fy = 0.0_f32;
    let mut stack = [0_u32; 64];
    let mut sp = 1_usize;
    stack[0] = 0;

    while sp > 0 {
        sp -= 1;
        let node = &arena[stack[sp] as usize];
        if node.mass <= 0.0 || node.leaf_vertex == (v_id as i32) {
            continue;
        }
        let dx = px - node.com_x;
        let dy = py - node.com_y;
        let dist_sq = dx * dx + dy * dy + 1e-4;
        let width = node.half_size * 2.0;

        if node.leaf_vertex != -2 || (width * width) < BH_THETA_SQ * dist_sq {
            // ForceAtlas2 1/d repulsion with short-range personal-space boost to prevent hub clumping
            let personal = 1.0 + 3.6 / (dist_sq + 0.36);
            let coeff = (k_rep * pmass * node.mass * personal) / dist_sq;
            fx += dx * coeff;
            fy += dy * coeff;
        } else {
            for &ch in &node.children {
                if ch != 0 && sp < stack.len() {
                    stack[sp] = ch;
                    sp += 1;
                }
            }
        }
    }
    (fx, fy)
}

fn normalize_coords_inplace(xs: &mut [f32], ys: &mut [f32], target_extent: f32) {
    if xs.is_empty() {
        return;
    }
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        if x < min_x {
            min_x = x;
        }
        if x > max_x {
            max_x = x;
        }
        if y < min_y {
            min_y = y;
        }
        if y > max_y {
            max_y = y;
        }
    }
    let mid_x = (min_x + max_x) * 0.5;
    let mid_y = (min_y + max_y) * 0.5;
    let half_span = ((max_x - min_x).max(max_y - min_y) * 0.5).max(1e-5);
    let scale = target_extent / half_span;
    for (x, y) in xs.iter_mut().zip(ys.iter_mut()) {
        *x = (*x - mid_x) * scale;
        *y = (*y - mid_y) * scale;
    }
}

/// Closed-form $O(N)$ initial coordinates (`[-0.92, 0.92]`) with zero iterative computation.
///
/// Places communities in an organic overlapping rosette with soft Gaussian-like radial falloff
/// so cluster cores stay distinct while outer halos blend naturally into a continuous nebula.
pub(super) fn closed_form_seed_positions(
    num_nodes: usize,
    communities: Option<&[u32]>,
) -> (Vec<f32>, Vec<f32>) {
    if num_nodes == 0 {
        return (Vec::new(), Vec::new());
    }
    if num_nodes == 1 {
        return (vec![0.0], vec![0.0]);
    }
    let mut xs = vec![0.0_f32; num_nodes];
    let mut ys = vec![0.0_f32; num_nodes];
    let n_f = num_nodes as f32;

    if let Some(comms) = communities {
        let mut counts: AHashMap<u32, usize> = AHashMap::new();
        for &c in comms {
            *counts.entry(c).or_insert(0) += 1;
        }
        let mut ordered: Vec<(u32, usize)> = counts.into_iter().collect();
        ordered.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let num_c = ordered.len().max(1);
        let mut c_map: AHashMap<u32, (usize, usize)> = AHashMap::with_capacity(num_c);
        for (idx, &(cid, cnt)) in ordered.iter().enumerate() {
            c_map.insert(cid, (idx, cnt));
        }
        let mut seen_in_c = vec![0_usize; num_c];
        for i in 0..num_nodes {
            let (c_idx, c_cnt) = c_map.get(&comms[i]).copied().unwrap_or((0, 1));
            let k = seen_in_c[c_idx];
            seen_in_c[c_idx] = k + 1;

            let (cx, cy) = if num_c == 1 {
                (0.0, 0.0)
            } else {
                // Arrange cluster centers around a cohesive annular ring so neighboring halos interlock
                let ring_t = ((c_idx as f32) + 0.5) / (num_c as f32);
                let wobble = 0.86 + 0.20 * ((c_idx as f32) * 1.732_050_8).sin();
                let cr = (0.20 + 0.26 * ring_t.sqrt()) * wobble;
                let ca = if num_c <= 10 {
                    TAU * (c_idx as f32) / (num_c as f32) + 0.37
                } else {
                    (c_idx as f32) * GOLDEN_ANGLE_RAD
                };
                (cr * ca.cos(), cr * ca.sin())
            };
            let share = ((c_cnt as f32) / n_f).sqrt().clamp(0.28, 0.76);
            let disk_r = 0.54 * share;
            let u_frac = (((k as f32) + 0.5) / (c_cnt.max(1) as f32)).clamp(0.001, 0.995);
            // Soft Rayleigh/Gaussian radial falloff: well-spaced core, feathered outer nebula halo
            let gaussian_r = 0.16 + (-((1.0 - u_frac * 0.88).ln())).sqrt() * 0.58;
            let la = ((k as f32) * GOLDEN_ANGLE_RAD + (c_idx as f32) * 0.83) % TAU;
            let aniso = 1.0 + 0.14 * (la * 2.0 + (c_idx as f32)).cos();
            let lr = disk_r * gaussian_r * aniso;
            xs[i] = cx + lr * la.cos();
            ys[i] = cy + lr * la.sin();
        }
        normalize_coords_inplace(&mut xs, &mut ys, 0.90);
    } else {
        for i in 0..num_nodes {
            let u_frac = (((i as f32) + 0.5) / n_f).clamp(0.001, 0.995);
            let r = (-((1.0 - u_frac * 0.90).ln())).sqrt() * 0.56;
            let a = ((i as f32) * GOLDEN_ANGLE_RAD) % TAU;
            let wobble = 1.0 + 0.10 * (a * 3.0).sin();
            xs[i] = r * wobble * a.cos();
            ys[i] = r * wobble * a.sin();
        }
        normalize_coords_inplace(&mut xs, &mut ys, 0.90);
    }
    (xs, ys)
}

fn build_symmetric_layout_csr(
    num_nodes: usize,
    edges: &[(u32, u32, f32)],
) -> (Vec<usize>, Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut counts = vec![0_usize; num_nodes];
    let mut max_w = 1e-6_f32;
    for &(u, v, w) in edges {
        let ui = u as usize;
        let vi = v as usize;
        if ui < num_nodes && vi < num_nodes && ui != vi {
            counts[ui] += 1;
            counts[vi] += 1;
            if w > max_w {
                max_w = w;
            }
        }
    }
    let mut indptr = Vec::with_capacity(num_nodes + 1);
    indptr.push(0);
    let mut acc = 0_usize;
    for &c in &counts {
        acc += c;
        indptr.push(acc);
    }
    let mut indices = vec![0_u32; acc];
    let mut weights = vec![0.0_f32; acc];
    let mut cursor = indptr[..num_nodes].to_vec();
    let inv_max_w = 1.0 / max_w;

    for &(u, v, w) in edges {
        let ui = u as usize;
        let vi = v as usize;
        if ui < num_nodes && vi < num_nodes && ui != vi {
            let nw = (w * inv_max_w).clamp(0.05, 1.0);
            let pu = cursor[ui];
            indices[pu] = v;
            weights[pu] = nw;
            cursor[ui] = pu + 1;

            let pv = cursor[vi];
            indices[pv] = u;
            weights[pv] = nw;
            cursor[vi] = pv + 1;
        }
    }

    let masses: Vec<f32> = (0..num_nodes)
        .map(|u| 1.0 + ((indptr[u + 1] - indptr[u]) as f32).ln_1p())
        .collect();
    (indptr, indices, weights, masses)
}

/// Explicitly compute 2D Barnes-Hut ForceAtlas2 coordinates (`[-1.0, 1.0]`).
///
/// Only uses `communities` if explicitly provided (`Some`); never triggers community detection or
/// PageRank behind the caller's back.
pub fn compute_layout_forceatlas2(
    graph: &Graph,
    iterations: u32,
    communities: Option<&[u32]>,
) -> Result<Layout2D> {
    let n = graph.num_nodes();
    if let Some(c) = communities
        && c.len() != n
    {
        return Err(Error::InvalidArgument(format!(
            "communities length ({}) must equal graph.num_nodes() ({n})",
            c.len()
        )));
    }
    if n == 0 {
        return Ok(Layout2D {
            x: Vec::new(),
            y: Vec::new(),
        });
    }
    if n == 1 {
        return Ok(Layout2D {
            x: vec![0.0],
            y: vec![0.0],
        });
    }

    let scale_world = (n as f32).sqrt() * 2.2;
    let (mut xs, mut ys) = closed_form_seed_positions(n, communities);
    for (x, y) in xs.iter_mut().zip(ys.iter_mut()) {
        *x *= scale_world;
        *y *= scale_world;
    }
    if iterations == 0 {
        normalize_coords_inplace(&mut xs, &mut ys, 0.92);
        return Ok(Layout2D { x: xs, y: ys });
    }

    let edges: Vec<(u32, u32, f32)> = if graph.is_disk_scanned() {
        let catalog = graph.disk_catalog()?;
        let mut all = Vec::with_capacity(catalog.num_edges.min(2_000_000));
        for chunk_idx in 0..catalog.num_chunks {
            let chunk = catalog.read_chunk(chunk_idx)?;
            let base_u = chunk.start_node;
            for r in 0..chunk.num_nodes {
                let u = (base_u + r) as u32;
                let s = chunk.indptr[r] as usize;
                let e = chunk.indptr[r + 1] as usize;
                for p in s..e {
                    let v = chunk.indices[p];
                    if catalog.directed || u < v {
                        all.push((u, v, chunk.weights[p]));
                    }
                }
            }
        }
        all
    } else {
        let csr = graph.as_csr()?;
        let mut all = Vec::with_capacity(csr.num_edges());
        for u in 0..csr.num_nodes {
            let s = csr.indptr[u] as usize;
            let e = csr.indptr[u + 1] as usize;
            let u32_id = u as u32;
            for p in s..e {
                let v = csr.indices[p];
                if csr.directed || u32_id < v {
                    all.push((u32_id, v, csr.weights[p]));
                }
            }
        }
        all
    };

    let (sym_indptr, sym_indices, sym_weights, masses) = build_symmetric_layout_csr(n, &edges);

    // Pre-allocate Barnes-Hut arena & velocity buffers outside iteration loop (Red Line 4)
    let mut arena: Vec<BhNode> = Vec::with_capacity(n * 3 + 16);
    let mut fx = vec![0.0_f32; n];
    let mut fy = vec![0.0_f32; n];
    let mut prev_fx = vec![0.0_f32; n];
    let mut prev_fy = vec![0.0_f32; n];
    let max_step_base = (scale_world * 0.14).max(1.5);

    for step in 0..iterations {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for i in 0..n {
            if xs[i] < min_x {
                min_x = xs[i];
            }
            if xs[i] > max_x {
                max_x = xs[i];
            }
            if ys[i] < min_y {
                min_y = ys[i];
            }
            if ys[i] > max_y {
                max_y = ys[i];
            }
        }
        let mid_x = (min_x + max_x) * 0.5;
        let mid_y = (min_y + max_y) * 0.5;
        let half_size = ((max_x - min_x).max(max_y - min_y) * 0.52).max(1e-2);

        arena.clear();
        arena.push(BhNode::new_region(mid_x, mid_y, half_size, 0));
        for v in 0..n {
            insert_bh_point(&mut arena, 0, v, xs[v], ys[v], masses[v], &xs, &ys, &masses);
        }

        let arena_ref = &arena;
        let xs_ref = &xs;
        let ys_ref = &ys;
        let masses_ref = &masses;
        let indptr_ref = &sym_indptr;
        let indices_ref = &sym_indices;
        let weights_ref = &sym_weights;

        fx.par_iter_mut()
            .zip(fy.par_iter_mut())
            .enumerate()
            .for_each(|(u, (out_fx, out_fy))| {
                let ux = xs_ref[u];
                let uy = ys_ref[u];
                let um = masses_ref[u];
                let (mut rx, mut ry) = eval_bh_repulsion(arena_ref, u, ux, uy, um, 2.5);

                // Linear ForceAtlas2 gravity balances 1/d cluster repulsion at O(sqrt(N)) galaxy radius
                rx -= ux * 1.65 * um;
                ry -= uy * 1.65 * um;

                let start = indptr_ref[u];
                let end = indptr_ref[u + 1];
                let deg_norm = 1.0 / (((end - start).max(1) as f32).sqrt());
                for pos in start..end {
                    let v = indices_ref[pos] as usize;
                    let w = weights_ref[pos];
                    let dx = xs_ref[v] - ux;
                    let dy = ys_ref[v] - uy;
                    let d = (dx * dx + dy * dy).sqrt();
                    if d > 1e-5 {
                        let same_c = communities.is_some_and(|c| c[u] == c[v]);
                        let cohesion = if same_c { 1.14 } else { 0.88 };
                        let att =
                            w * cohesion * deg_norm * (1.0 + d * 0.65).ln() / (d + 1.8) * 2.15;
                        rx += dx * att;
                        ry += dy * att;
                    }
                }
                *out_fx = rx;
                *out_fy = ry;
            });

        let mut total_swing = 0.0_f64;
        let mut total_traction = 0.0_f64;
        for i in 0..n {
            let sdx = fx[i] - prev_fx[i];
            let sdy = fy[i] - prev_fy[i];
            let swing = (sdx * sdx + sdy * sdy).sqrt() as f64;
            let tdx = fx[i] + prev_fx[i];
            let tdy = fy[i] + prev_fy[i];
            let traction = ((tdx * tdx + tdy * tdy).sqrt() * 0.5) as f64;
            let m = masses[i] as f64;
            total_swing += m * swing;
            total_traction += m * traction;
        }
        let global_speed = if step == 0 {
            0.35_f32
        } else {
            ((0.5 * total_traction / (total_swing + 1.0)) as f32).clamp(0.05, 1.5)
        };
        let cool = 1.0 - 0.65 * ((step as f32) / (iterations.max(1) as f32));
        let step_cap = max_step_base * cool;

        for i in 0..n {
            let sdx = fx[i] - prev_fx[i];
            let sdy = fy[i] - prev_fy[i];
            let swing = (sdx * sdx + sdy * sdy).sqrt();
            let node_speed = (0.18 * global_speed * cool) / (1.0 + global_speed * swing.sqrt());
            let mut dx = fx[i] * node_speed;
            let mut dy = fy[i] * node_speed;
            let step_len = (dx * dx + dy * dy).sqrt();
            if step_len > step_cap {
                let s = step_cap / step_len;
                dx *= s;
                dy *= s;
            }
            xs[i] += dx;
            ys[i] += dy;
            prev_fx[i] = fx[i];
            prev_fy[i] = fy[i];
        }
    }

    normalize_coords_inplace(&mut xs, &mut ys, 0.92);
    Ok(Layout2D { x: xs, y: ys })
}
