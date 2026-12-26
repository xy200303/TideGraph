//! Pure zero-compute interactive Cosmos.gl (`@cosmos.gl/graph` WebGL GPU) HTML serialization
//! (`export_html` / `to_html_with`) and explicit standalone 2D Barnes-Hut ForceAtlas2 layout
//! (`layout_forceatlas2`).
//!
//! Design rule: `export_html` / `to_html` strictly serializes the existing `Graph` topology and
//! only attaches `coords`, `communities`, or `node_scores` that the caller explicitly supplies —
//! it never triggers hidden community detection, centrality, or layout iterations.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::f32::consts::TAU;
use std::path::Path;

use ahash::AHashMap;
use rayon::prelude::*;
use serde::Serialize;
use tg_core::{CsrGraph, DiskGraphCatalog, Error, RecordBatch, Result};

use crate::graph_handle::Graph;

const HTML_TEMPLATE: &str = include_str!("viz_template.html");
const GOLDEN_ANGLE_RAD: f32 = 2.399_963_1;
const BH_MAX_DEPTH: usize = 14;
const BH_THETA_SQ: f32 = 0.5625;

/// Options controlling pure interactive Cosmograph HTML export (`export_html_with` / `to_html_with`).
///
/// No graph mining or iterative layout algorithm runs automatically during export:
/// - When `coords` is `None`, nodes start on an $O(N)$ closed-form spiral and Cosmograph's
///   browser-side WebGL GPU force simulation positions them interactively.
/// - When `communities` is `None`, nodes render in a uniform color without community panels.
/// - When `node_scores` is `None`, node radii scale by $O(1)$ CSR degree.
#[derive(Debug, Clone)]
pub struct VizOpts {
    /// Document title shown in the browser tab and top toolbar.
    pub title: String,
    /// Maximum number of vertices serialized into the HTML payload (`>= 1`).
    pub max_nodes: usize,
    /// Maximum number of edges serialized into the HTML payload (`>= 1`).
    pub max_edges: usize,
    /// Optional precomputed `(x, y)` coordinates (`each length == graph.num_nodes()`).
    pub coords: Option<(Vec<f32>, Vec<f32>)>,
    /// Optional precomputed community label per vertex (`length == graph.num_nodes()`).
    pub communities: Option<Vec<u32>>,
    /// Optional precomputed vertex score per vertex (`length == graph.num_nodes()`).
    pub node_scores: Option<Vec<f32>>,
    /// Open the HTML viewer in dark theme by default (`true` = dark, `false` = light).
    pub dark_mode: bool,
}

impl Default for VizOpts {
    fn default() -> Self {
        Self {
            title: "TideGraph Network Explorer".to_string(),
            max_nodes: 100_000,
            max_edges: 500_000,
            coords: None,
            communities: None,
            node_scores: None,
            dark_mode: true,
        }
    }
}

impl VizOpts {
    /// Construct default pure-export visualization options (`max_nodes = 100_000`, `max_edges = 500_000`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the viewer title.
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = title.into();
        self
    }

    /// Set maximum serialized node count (`>= 1`).
    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes.max(1);
        self
    }

    /// Set maximum serialized edge count (`>= 1`).
    pub fn with_max_edges(mut self, max_edges: usize) -> Self {
        self.max_edges = max_edges.max(1);
        self
    }

    /// Attach explicit precomputed `(x, y)` coordinates (`each length == num_nodes`).
    pub fn with_coords(mut self, x: Vec<f32>, y: Vec<f32>) -> Self {
        self.coords = Some((x, y));
        self
    }

    /// Attach explicit precomputed [`Layout2D`] coordinates.
    pub fn with_layout(mut self, layout: &Layout2D) -> Self {
        self.coords = Some((layout.x.clone(), layout.y.clone()));
        self
    }

    /// Attach explicit precomputed per-vertex community IDs (`length == num_nodes`).
    pub fn with_communities(mut self, communities: Vec<u32>) -> Self {
        self.communities = Some(communities);
        self
    }

    /// Attach explicit precomputed per-vertex scores (`length == num_nodes`).
    pub fn with_node_scores(mut self, scores: Vec<f32>) -> Self {
        self.node_scores = Some(scores);
        self
    }

    /// Configure initial light/dark theme (`true` = dark, `false` = light).
    pub fn with_dark_mode(mut self, dark_mode: bool) -> Self {
        self.dark_mode = dark_mode;
        self
    }
}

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
fn closed_form_seed_positions(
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

#[derive(Serialize)]
struct HtmlPayload {
    meta: HtmlMeta,
    nodes: HtmlNodes,
    edges: HtmlEdges,
    communities: Vec<HtmlCommunity>,
    super_edges: Vec<HtmlSuperEdge>,
}

#[derive(Serialize)]
struct HtmlMeta {
    title: String,
    total_nodes: usize,
    total_edges: usize,
    directed: bool,
    sampled: bool,
    has_coords: bool,
    has_communities: bool,
    has_scores: bool,
}

#[derive(Serialize)]
struct HtmlNodes {
    orig_id: Vec<u32>,
    x: Vec<f32>,
    y: Vec<f32>,
    degree: Vec<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    comm: Option<Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    score: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    names: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    props: Option<Vec<BTreeMap<String, serde_json::Value>>>,
}

#[derive(Serialize)]
struct HtmlEdges {
    src: Vec<u32>,
    dst: Vec<u32>,
    weight: Vec<f32>,
}

#[derive(Serialize)]
struct HtmlCommunity {
    id: u32,
    count: usize,
    internal_edges: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_hub: Option<String>,
    cx: f32,
    cy: f32,
}

#[derive(Serialize)]
struct HtmlSuperEdge {
    src: u32,
    dst: u32,
    count: u64,
    weight: f64,
}

#[derive(Default)]
struct CommAccum {
    count: usize,
    internal_edges: u64,
    best_hub_node: usize,
    best_hub_rank: f64,
}

fn validate_optional_inputs(total_nodes: usize, opts: &VizOpts) -> Result<()> {
    if let Some((ref xs, ref ys)) = opts.coords
        && (xs.len() != total_nodes || ys.len() != total_nodes)
    {
        return Err(Error::InvalidArgument(format!(
            "VizOpts.coords lengths ({}, {}) must equal graph.num_nodes() ({total_nodes})",
            xs.len(),
            ys.len()
        )));
    }
    if let Some(ref c) = opts.communities
        && c.len() != total_nodes
    {
        return Err(Error::InvalidArgument(format!(
            "VizOpts.communities length ({}) must equal graph.num_nodes() ({total_nodes})",
            c.len()
        )));
    }
    if let Some(ref s) = opts.node_scores
        && s.len() != total_nodes
    {
        return Err(Error::InvalidArgument(format!(
            "VizOpts.node_scores length ({}) must equal graph.num_nodes() ({total_nodes})",
            s.len()
        )));
    }
    Ok(())
}

fn extract_node_props_for_subset(
    batch: &RecordBatch,
    selected_orig_ids: &[u32],
) -> Vec<BTreeMap<String, serde_json::Value>> {
    use arrow_array::{
        Array, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array, LargeStringArray,
        StringArray, UInt32Array, UInt64Array,
    };

    let max_cols = batch.num_columns().min(6);
    let mut rows = vec![BTreeMap::new(); selected_orig_ids.len()];
    let schema = batch.schema();

    for col_idx in 0..max_cols {
        let col_name = schema.field(col_idx).name().clone();
        let col = batch.column(col_idx);
        for (out_pos, &orig_u32) in selected_orig_ids.iter().enumerate() {
            let r = orig_u32 as usize;
            if r >= col.len() || col.is_null(r) {
                continue;
            }
            let val = if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
                Some(serde_json::Value::String(a.value(r).to_string()))
            } else if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
                Some(serde_json::Value::String(a.value(r).to_string()))
            } else if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
                Some(serde_json::json!(a.value(r)))
            } else if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
                Some(serde_json::json!(a.value(r)))
            } else if let Some(a) = col.as_any().downcast_ref::<UInt64Array>() {
                Some(serde_json::json!(a.value(r)))
            } else if let Some(a) = col.as_any().downcast_ref::<UInt32Array>() {
                Some(serde_json::json!(a.value(r)))
            } else if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
                Some(serde_json::json!((a.value(r) * 1e4).round() / 1e4))
            } else if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
                Some(serde_json::json!(((a.value(r) as f64) * 1e4).round() / 1e4))
            } else {
                col.as_any()
                    .downcast_ref::<BooleanArray>()
                    .map(|a| serde_json::Value::Bool(a.value(r)))
            };
            if let Some(v) = val {
                rows[out_pos].insert(col_name.clone(), v);
            }
        }
    }
    rows
}

struct SerializedTopology {
    selected_orig_ids: Vec<u32>,
    selected_degrees: Vec<u32>,
    edges: Vec<(u32, u32, f32)>,
    sampled_edges: bool,
    comm_stats: AHashMap<u32, CommAccum>,
    super_edge_map: AHashMap<(u32, u32), (u64, f64)>,
    node_props: Option<Vec<BTreeMap<String, serde_json::Value>>>,
}

fn select_subset_ids(
    total_nodes: usize,
    max_nodes: usize,
    degrees: &[u32],
    scores: Option<&[f32]>,
) -> Vec<u32> {
    if total_nodes <= max_nodes {
        return (0..total_nodes as u32).collect();
    }
    let mut ids: Vec<u32> = (0..total_nodes as u32).collect();
    if let Some(sc) = scores {
        ids.sort_by(|&a, &b| {
            sc[b as usize]
                .partial_cmp(&sc[a as usize])
                .unwrap_or(Ordering::Equal)
        });
    } else {
        ids.sort_unstable_by(|&a, &b| {
            degrees[b as usize]
                .cmp(&degrees[a as usize])
                .then_with(|| a.cmp(&b))
        });
    }
    ids.truncate(max_nodes);
    ids.sort_unstable();
    ids
}

fn serialize_in_memory_csr(csr: &CsrGraph, opts: &VizOpts) -> SerializedTopology {
    let n = csr.num_nodes;
    let all_degrees: Vec<u32> = (0..n)
        .map(|u| (csr.indptr[u + 1] - csr.indptr[u]) as u32)
        .collect();
    let selected_orig_ids =
        select_subset_ids(n, opts.max_nodes, &all_degrees, opts.node_scores.as_deref());
    let mut orig_to_local: AHashMap<u32, u32> = AHashMap::with_capacity(selected_orig_ids.len());
    for (local_idx, &orig) in selected_orig_ids.iter().enumerate() {
        orig_to_local.insert(orig, local_idx as u32);
    }

    let mut comm_stats: AHashMap<u32, CommAccum> = AHashMap::new();
    let mut super_edge_map: AHashMap<(u32, u32), (u64, f64)> = AHashMap::new();
    let mut edges = Vec::with_capacity(csr.num_edges().min(opts.max_edges));
    let mut sampled_edges = false;

    for u in 0..n {
        let rank_u = opts
            .node_scores
            .as_ref()
            .map_or(all_degrees[u] as f64, |s| s[u] as f64);
        if let Some(ref comms) = opts.communities {
            let cu = comms[u];
            let entry = comm_stats.entry(cu).or_insert_with(|| CommAccum {
                best_hub_node: u,
                best_hub_rank: rank_u,
                ..CommAccum::default()
            });
            entry.count += 1;
            if rank_u > entry.best_hub_rank {
                entry.best_hub_rank = rank_u;
                entry.best_hub_node = u;
            }
        }

        let local_u = orig_to_local.get(&(u as u32)).copied();
        let start = csr.indptr[u] as usize;
        let end = csr.indptr[u + 1] as usize;
        for pos in start..end {
            let v = csr.indices[pos] as usize;
            let w = csr.weights[pos];
            if let Some(ref comms) = opts.communities {
                let cu = comms[u];
                let cv = comms[v];
                if cu == cv {
                    if csr.directed || u <= v {
                        if let Some(st) = comm_stats.get_mut(&cu) {
                            st.internal_edges += 1;
                        }
                    }
                } else if csr.directed || u < v {
                    let key = if cu < cv { (cu, cv) } else { (cv, cu) };
                    let se = super_edge_map.entry(key).or_insert((0, 0.0));
                    se.0 += 1;
                    se.1 += (w.max(0.0)) as f64;
                }
            }

            if let Some(lu) = local_u
                && let Some(&lv) = orig_to_local.get(&(v as u32))
                && lu != lv
                && (csr.directed || lu < lv)
            {
                if edges.len() < opts.max_edges {
                    edges.push((lu, lv, w));
                } else {
                    sampled_edges = true;
                }
            }
        }
    }

    let selected_degrees = selected_orig_ids
        .iter()
        .map(|&orig| all_degrees[orig as usize])
        .collect();
    let node_props = csr
        .node_properties
        .as_ref()
        .map(|batch| extract_node_props_for_subset(batch, &selected_orig_ids));

    SerializedTopology {
        selected_orig_ids,
        selected_degrees,
        edges,
        sampled_edges,
        comm_stats,
        super_edge_map,
        node_props,
    }
}

fn serialize_disk_catalog(
    catalog: &DiskGraphCatalog,
    opts: &VizOpts,
) -> Result<SerializedTopology> {
    let n = catalog.num_nodes;
    let selected_orig_ids: Vec<u32> = if n <= opts.max_nodes {
        (0..n as u32).collect()
    } else if let Some(ref sc) = opts.node_scores {
        let mut ids: Vec<u32> = (0..n as u32).collect();
        ids.sort_by(|&a, &b| {
            sc[b as usize]
                .partial_cmp(&sc[a as usize])
                .unwrap_or(Ordering::Equal)
        });
        ids.truncate(opts.max_nodes);
        ids.sort_unstable();
        ids
    } else {
        (0..opts.max_nodes as u32).collect()
    };

    let mut orig_to_local: AHashMap<u32, u32> = AHashMap::with_capacity(selected_orig_ids.len());
    for (local_idx, &orig) in selected_orig_ids.iter().enumerate() {
        orig_to_local.insert(orig, local_idx as u32);
    }

    let mut comm_stats: AHashMap<u32, CommAccum> = AHashMap::new();
    let mut super_edge_map: AHashMap<(u32, u32), (u64, f64)> = AHashMap::new();
    let mut selected_degrees = vec![0_u32; selected_orig_ids.len()];
    let mut edges = Vec::with_capacity(catalog.num_edges.min(opts.max_edges));
    let mut sampled_edges = false;

    for chunk_idx in 0..catalog.num_chunks {
        let chunk = catalog.read_chunk(chunk_idx)?;
        let base_u = chunk.start_node;
        for local_row in 0..chunk.num_nodes {
            let u = base_u + local_row;
            if u >= n {
                break;
            }
            let start = chunk.indptr[local_row] as usize;
            let end = chunk.indptr[local_row + 1] as usize;
            let deg_u = (end - start) as u32;
            let rank_u = opts
                .node_scores
                .as_ref()
                .map_or(deg_u as f64, |s| s[u] as f64);

            if let Some(ref comms) = opts.communities {
                let cu = comms[u];
                let entry = comm_stats.entry(cu).or_insert_with(|| CommAccum {
                    best_hub_node: u,
                    best_hub_rank: rank_u,
                    ..CommAccum::default()
                });
                entry.count += 1;
                if rank_u > entry.best_hub_rank {
                    entry.best_hub_rank = rank_u;
                    entry.best_hub_node = u;
                }
            }

            let local_u = orig_to_local.get(&(u as u32)).copied();
            if let Some(lu) = local_u {
                selected_degrees[lu as usize] = deg_u;
            }

            for pos in start..end {
                let v = chunk.indices[pos] as usize;
                if v >= n {
                    continue;
                }
                let w = chunk.weights[pos];
                if let Some(ref comms) = opts.communities {
                    let cu = comms[u];
                    let cv = comms[v];
                    if cu == cv {
                        if catalog.directed || u <= v {
                            if let Some(st) = comm_stats.get_mut(&cu) {
                                st.internal_edges += 1;
                            }
                        }
                    } else if catalog.directed || u < v {
                        let key = if cu < cv { (cu, cv) } else { (cv, cu) };
                        let se = super_edge_map.entry(key).or_insert((0, 0.0));
                        se.0 += 1;
                        se.1 += (w.max(0.0)) as f64;
                    }
                }

                if let Some(lu) = local_u
                    && let Some(&lv) = orig_to_local.get(&(v as u32))
                    && lu != lv
                    && (catalog.directed || lu < lv)
                {
                    if edges.len() < opts.max_edges {
                        edges.push((lu, lv, w));
                    } else {
                        sampled_edges = true;
                    }
                }
            }
        }
    }

    Ok(SerializedTopology {
        selected_orig_ids,
        selected_degrees,
        edges,
        sampled_edges,
        comm_stats,
        super_edge_map,
        node_props: None,
    })
}

fn escape_html_text(raw: &str) -> String {
    raw.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Pure zero-compute serialization of [`Graph`] into an interactive Cosmograph HTML string.
///
/// Only serializes existing graph topology plus explicitly supplied `opts.coords`,
/// `opts.communities`, and `opts.node_scores`.
pub fn render_interactive_html(graph: &Graph, opts: &VizOpts) -> Result<String> {
    let total_nodes = graph.num_nodes();
    let total_edges = graph.num_edges();
    let directed = graph.is_directed();
    validate_optional_inputs(total_nodes, opts)?;

    let all_names = graph.load_node_names()?;
    let topo = if total_nodes == 0 {
        SerializedTopology {
            selected_orig_ids: Vec::new(),
            selected_degrees: Vec::new(),
            edges: Vec::new(),
            sampled_edges: false,
            comm_stats: AHashMap::new(),
            super_edge_map: AHashMap::new(),
            node_props: None,
        }
    } else if graph.is_disk_scanned() {
        serialize_disk_catalog(graph.disk_catalog()?, opts)?
    } else {
        serialize_in_memory_csr(graph.as_csr()?, opts)
    };

    let local_n = topo.selected_orig_ids.len();
    let local_comms: Option<Vec<u32>> = opts.communities.as_ref().map(|comms| {
        topo.selected_orig_ids
            .iter()
            .map(|&orig| comms[orig as usize])
            .collect()
    });
    let local_scores: Option<Vec<f32>> = opts.node_scores.as_ref().map(|scores| {
        topo.selected_orig_ids
            .iter()
            .map(|&orig| scores[orig as usize])
            .collect()
    });

    let has_coords = opts.coords.is_some();
    let (xs, ys) = if let Some((ref full_x, ref full_y)) = opts.coords {
        let sx: Vec<f32> = topo
            .selected_orig_ids
            .iter()
            .map(|&orig| full_x[orig as usize])
            .collect();
        let sy: Vec<f32> = topo
            .selected_orig_ids
            .iter()
            .map(|&orig| full_y[orig as usize])
            .collect();
        (sx, sy)
    } else {
        closed_form_seed_positions(local_n, local_comms.as_deref())
    };

    let (html_communities, html_super_edges) = if let Some(ref lc) = local_comms {
        let mut ordered_comms: Vec<(u32, CommAccum)> = topo.comm_stats.into_iter().collect();
        ordered_comms.sort_by(|a, b| b.1.count.cmp(&a.1.count).then_with(|| a.0.cmp(&b.0)));

        let mut c_idx_map: AHashMap<u32, usize> = AHashMap::with_capacity(ordered_comms.len());
        for (idx, &(cid, _)) in ordered_comms.iter().enumerate() {
            c_idx_map.insert(cid, idx);
        }
        let mut sum_x = vec![0.0_f64; ordered_comms.len()];
        let mut sum_y = vec![0.0_f64; ordered_comms.len()];
        let mut cnt_xy = vec![0_usize; ordered_comms.len()];
        for i in 0..local_n {
            if let Some(&idx) = c_idx_map.get(&lc[i]) {
                sum_x[idx] += xs[i] as f64;
                sum_y[idx] += ys[i] as f64;
                cnt_xy[idx] += 1;
            }
        }
        let num_c = ordered_comms.len().max(1);
        let comms_out: Vec<HtmlCommunity> = ordered_comms
            .into_iter()
            .enumerate()
            .map(|(idx, (cid, st))| {
                let (cx, cy) = if cnt_xy[idx] > 0 {
                    (
                        (sum_x[idx] / (cnt_xy[idx] as f64)) as f32,
                        (sum_y[idx] / (cnt_xy[idx] as f64)) as f32,
                    )
                } else {
                    let r = 0.70 * (((idx as f32) + 0.5) / (num_c as f32)).sqrt();
                    let a = (idx as f32) * GOLDEN_ANGLE_RAD;
                    (r * a.cos(), r * a.sin())
                };
                let top_hub = all_names
                    .as_ref()
                    .and_then(|names| names.get(st.best_hub_node).cloned())
                    .or_else(|| Some(format!("#{}", st.best_hub_node)));
                HtmlCommunity {
                    id: cid,
                    count: st.count,
                    internal_edges: st.internal_edges,
                    top_hub,
                    cx,
                    cy,
                }
            })
            .collect();

        let mut se_out: Vec<HtmlSuperEdge> = topo
            .super_edge_map
            .into_iter()
            .map(|((src, dst), (count, weight))| HtmlSuperEdge {
                src,
                dst,
                count,
                weight,
            })
            .collect();
        se_out.sort_by(|a, b| b.weight.partial_cmp(&a.weight).unwrap_or(Ordering::Equal));
        if se_out.len() > 2_500 {
            se_out.truncate(2_500);
        }
        (comms_out, se_out)
    } else {
        (Vec::new(), Vec::new())
    };

    let subset_names = all_names.map(|names| {
        topo.selected_orig_ids
            .iter()
            .map(|&orig| {
                names
                    .get(orig as usize)
                    .cloned()
                    .unwrap_or_else(|| format!("#{orig}"))
            })
            .collect()
    });

    let mut edge_src = Vec::with_capacity(topo.edges.len());
    let mut edge_dst = Vec::with_capacity(topo.edges.len());
    let mut edge_weight = Vec::with_capacity(topo.edges.len());
    for &(u, v, w) in &topo.edges {
        edge_src.push(u);
        edge_dst.push(v);
        edge_weight.push(w);
    }

    let payload = HtmlPayload {
        meta: HtmlMeta {
            title: opts.title.clone(),
            total_nodes,
            total_edges,
            directed,
            sampled: local_n < total_nodes || topo.sampled_edges,
            has_coords,
            has_communities: local_comms.is_some(),
            has_scores: local_scores.is_some(),
        },
        nodes: HtmlNodes {
            orig_id: topo.selected_orig_ids,
            x: xs,
            y: ys,
            degree: topo.selected_degrees,
            comm: local_comms,
            score: local_scores,
            names: subset_names,
            props: topo.node_props,
        },
        edges: HtmlEdges {
            src: edge_src,
            dst: edge_dst,
            weight: edge_weight,
        },
        communities: html_communities,
        super_edges: html_super_edges,
    };

    let json_raw = serde_json::to_string(&payload)?.replace("</", "<\\/");
    let html = HTML_TEMPLATE
        .replace("__TG_TITLE__", &escape_html_text(&opts.title))
        .replace(
            "__TG_THEME__",
            if opts.dark_mode { "dark" } else { "light" },
        )
        .replace("__TG_JSON_DATA__", &json_raw);
    Ok(html)
}

/// Export a pure zero-compute interactive Cosmograph HTML file to `html_path`.
pub fn export_interactive_html(graph: &Graph, html_path: &Path, opts: &VizOpts) -> Result<()> {
    if let Some(parent) = html_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let html = render_interactive_html(graph, opts)?;
    std::fs::write(html_path, html)?;
    Ok(())
}
