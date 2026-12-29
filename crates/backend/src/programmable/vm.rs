//! Zero-allocation stack-VM evaluator (`EvalContext`, `CompiledExpr::eval`) and SIMD-friendly vector/sparse kernels.

use super::columns::{EdgeFeatureTable, NodeFeatureTable};
use super::compile::{CompiledExpr, I64Operand, VmInstr};
use super::ir::{BinaryOp, NodeSide, UnaryOp};
use super::{MAX_KERNEL_LOCALS, MAX_VM_STACK};

/// Borrowed execution context passed to [`CompiledExpr::eval`] inside tight Rayon inner loops.
pub struct EvalContext<'a> {
    pub u: usize,
    pub v: usize,
    pub nodes: Option<&'a NodeFeatureTable>,
    pub edges: Option<&'a EdgeFeatureTable>,
    pub edge_idx: usize,
    pub edge_weight: f32,
    pub edge_ts_ms: Option<i64>,
    pub states: &'a [f32],
    pub init_states: &'a [f32],
    pub channels: usize,
    pub cur_channel: usize,
    pub agg_val: f32,
    pub has_msg: bool,
    pub out_degrees: &'a [u32],
    pub in_degrees: &'a [u32],
    pub out_weight_sums: &'a [f32],
    pub iter: u32,
}

impl CompiledExpr {
    /// Execute compiled bytecode with zero heap allocations.
    #[inline]
    pub fn eval(&self, ctx: &EvalContext<'_>) -> f32 {
        let mut stack = [0.0_f32; MAX_VM_STACK];
        let mut sp = 0_usize;
        let mut locals = [0.0_f32; MAX_KERNEL_LOCALS];
        let mut pc = 0_usize;

        let read_i64 = |op: I64Operand| -> i64 {
            match op {
                I64Operand::NodeCol { side, idx } => {
                    let vid = match side {
                        NodeSide::U => ctx.u,
                        NodeSide::V => ctx.v,
                    };
                    ctx.nodes.map_or(0, |nt| nt.i64_cols[idx as usize].1[vid])
                }
                I64Operand::EdgeTs => ctx.edge_ts_ms.unwrap_or_else(|| {
                    ctx.edges
                        .and_then(|et| et.timestamps_ms.as_ref().map(|t| t[ctx.edge_idx]))
                        .unwrap_or(0)
                }),
            }
        };

        while pc < self.instrs.len() {
            let ins = self.instrs[pc];
            pc += 1;
            match ins {
                VmInstr::PushConst(v) => {
                    stack[sp] = v;
                    sp += 1;
                }
                VmInstr::LoadLocal(slot) => {
                    stack[sp] = locals[slot as usize];
                    sp += 1;
                }
                VmInstr::StoreLocalPop(slot) => {
                    sp -= 1;
                    locals[slot as usize] = stack[sp];
                }
                VmInstr::LoadNodeF32 { side, idx } => {
                    let vid = match side {
                        NodeSide::U => ctx.u,
                        NodeSide::V => ctx.v,
                    };
                    let val = ctx.nodes.map_or(0.0, |nt| nt.f32_cols[idx as usize].1[vid]);
                    stack[sp] = val;
                    sp += 1;
                }
                VmInstr::LoadNodeI64AsF32 { side, idx } => {
                    let vid = match side {
                        NodeSide::U => ctx.u,
                        NodeSide::V => ctx.v,
                    };
                    let val = ctx
                        .nodes
                        .map_or(0.0, |nt| nt.i64_cols[idx as usize].1[vid] as f32);
                    stack[sp] = val;
                    sp += 1;
                }
                VmInstr::LoadVecElem { side, dim_idx } => {
                    let vid = match side {
                        NodeSide::U => ctx.u,
                        NodeSide::V => ctx.v,
                    };
                    let val = ctx
                        .nodes
                        .and_then(|nt| {
                            if let Some((d, ref raw)) = nt.raw_vectors {
                                let di = dim_idx as usize;
                                (di < d).then(|| raw[vid * d + di])
                            } else if let Some(ref nv) = nt.norm_vectors {
                                let di = dim_idx as usize;
                                (di < nv.dim).then(|| nv.normalized_data[vid * nv.dim + di])
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0.0);
                    stack[sp] = val;
                    sp += 1;
                }
                VmInstr::CmpI64 { op, lhs, rhs } => {
                    let a = read_i64(lhs);
                    let b = read_i64(rhs);
                    let res = match op {
                        BinaryOp::Eq => a == b,
                        BinaryOp::Ne => a != b,
                        BinaryOp::Lt => a < b,
                        BinaryOp::Le => a <= b,
                        BinaryOp::Gt => a > b,
                        BinaryOp::Ge => a >= b,
                        _ => false,
                    };
                    stack[sp] = if res { 1.0 } else { 0.0 };
                    sp += 1;
                }
                VmInstr::SubI64ToF32 { lhs, rhs } => {
                    let a = read_i64(lhs);
                    let b = read_i64(rhs);
                    stack[sp] = (a.wrapping_sub(b)) as f32;
                    sp += 1;
                }
                VmInstr::SimCosine => {
                    let val = ctx
                        .nodes
                        .and_then(|nt| nt.norm_vectors.as_ref())
                        .map_or(0.0, |nv| {
                            if nv.is_zero_vec[ctx.u] || nv.is_zero_vec[ctx.v] {
                                0.0
                            } else {
                                let d = nv.dim;
                                let su = &nv.normalized_data[(ctx.u * d)..((ctx.u + 1) * d)];
                                let sv = &nv.normalized_data[(ctx.v * d)..((ctx.v + 1) * d)];
                                dot_f32(su, sv).clamp(-1.0, 1.0)
                            }
                        });
                    stack[sp] = val;
                    sp += 1;
                }
                VmInstr::VecDot => {
                    let val = eval_raw_vec_pair(ctx.nodes, ctx.u, ctx.v, dot_f32);
                    stack[sp] = val;
                    sp += 1;
                }
                VmInstr::VecL2 => {
                    let sq = eval_raw_vec_pair(ctx.nodes, ctx.u, ctx.v, l2_sq_f32);
                    stack[sp] = sq.sqrt();
                    sp += 1;
                }
                VmInstr::VecL1 => {
                    let l1 = eval_raw_vec_pair(ctx.nodes, ctx.u, ctx.v, l1_f32);
                    stack[sp] = l1;
                    sp += 1;
                }
                VmInstr::VecRbf(gamma) => {
                    let sq = eval_raw_vec_pair(ctx.nodes, ctx.u, ctx.v, l2_sq_f32);
                    stack[sp] = (-gamma * sq).exp();
                    sp += 1;
                }
                VmInstr::SimJaccard => {
                    let (inter, wu, wv) = sparse_intersection(ctx.nodes, ctx.u, ctx.v);
                    let denom = wu + wv - inter;
                    stack[sp] = if denom > 1e-12 { inter / denom } else { 0.0 };
                    sp += 1;
                }
                VmInstr::SimOverlap => {
                    let (inter, wu, wv) = sparse_intersection(ctx.nodes, ctx.u, ctx.v);
                    let denom = wu.min(wv);
                    stack[sp] = if denom > 1e-12 { inter / denom } else { 0.0 };
                    sp += 1;
                }
                VmInstr::SimDice => {
                    let (inter, wu, wv) = sparse_intersection(ctx.nodes, ctx.u, ctx.v);
                    let denom = wu + wv;
                    stack[sp] = if denom > 1e-12 {
                        (2.0 * inter) / denom
                    } else {
                        0.0
                    };
                    sp += 1;
                }
                VmInstr::SimTversky { alpha, beta } => {
                    let (inter, wu, wv) = sparse_intersection(ctx.nodes, ctx.u, ctx.v);
                    let only_u = (wu - inter).max(0.0);
                    let only_v = (wv - inter).max(0.0);
                    let denom = inter + alpha * only_u + beta * only_v;
                    stack[sp] = if denom > 1e-12 { inter / denom } else { 0.0 };
                    sp += 1;
                }
                VmInstr::SharedFeatures => {
                    let (inter, _, _) = sparse_intersection(ctx.nodes, ctx.u, ctx.v);
                    stack[sp] = inter;
                    sp += 1;
                }
                VmInstr::DistHaversineF32 { lat_idx, lon_idx } => {
                    let val = ctx.nodes.map_or(0.0, |nt| {
                        let lats = &nt.f32_cols[lat_idx as usize].1;
                        let lons = &nt.f32_cols[lon_idx as usize].1;
                        haversine_km(lats[ctx.u], lons[ctx.u], lats[ctx.v], lons[ctx.v])
                    });
                    stack[sp] = val;
                    sp += 1;
                }
                VmInstr::LoadCurrentState(side) => {
                    let vid = match side {
                        NodeSide::U => ctx.u,
                        NodeSide::V => ctx.v,
                    };
                    let idx = vid * ctx.channels + ctx.cur_channel;
                    stack[sp] = ctx.states.get(idx).copied().unwrap_or(0.0);
                    sp += 1;
                }
                VmInstr::LoadState { side, channel } => {
                    let vid = match side {
                        NodeSide::U => ctx.u,
                        NodeSide::V => ctx.v,
                    };
                    let idx = vid * ctx.channels + (channel as usize);
                    stack[sp] = ctx.states.get(idx).copied().unwrap_or(0.0);
                    sp += 1;
                }
                VmInstr::LoadInitStateV => {
                    let idx = ctx.v * ctx.channels + ctx.cur_channel;
                    stack[sp] = ctx.init_states.get(idx).copied().unwrap_or(0.0);
                    sp += 1;
                }
                VmInstr::LoadAgg => {
                    stack[sp] = ctx.agg_val;
                    sp += 1;
                }
                VmInstr::LoadHasMsg => {
                    stack[sp] = if ctx.has_msg { 1.0 } else { 0.0 };
                    sp += 1;
                }
                VmInstr::LoadEdgeWeight => {
                    stack[sp] = ctx.edge_weight;
                    sp += 1;
                }
                VmInstr::LoadEdgeTimestampF32 => {
                    let ts = ctx.edge_ts_ms.unwrap_or_else(|| {
                        ctx.edges
                            .and_then(|et| et.timestamps_ms.as_ref().map(|t| t[ctx.edge_idx]))
                            .unwrap_or(0)
                    });
                    stack[sp] = ts as f32;
                    sp += 1;
                }
                VmInstr::LoadEdgeF32(idx) => {
                    let val = ctx
                        .edges
                        .map_or(0.0, |et| et.f32_cols[idx as usize].1[ctx.edge_idx]);
                    stack[sp] = val;
                    sp += 1;
                }
                VmInstr::LoadOutDegree(side) => {
                    let vid = match side {
                        NodeSide::U => ctx.u,
                        NodeSide::V => ctx.v,
                    };
                    stack[sp] = ctx.out_degrees.get(vid).copied().unwrap_or(0) as f32;
                    sp += 1;
                }
                VmInstr::LoadInDegree(side) => {
                    let vid = match side {
                        NodeSide::U => ctx.u,
                        NodeSide::V => ctx.v,
                    };
                    stack[sp] = ctx.in_degrees.get(vid).copied().unwrap_or(0) as f32;
                    sp += 1;
                }
                VmInstr::LoadOutWeightSum(side) => {
                    let vid = match side {
                        NodeSide::U => ctx.u,
                        NodeSide::V => ctx.v,
                    };
                    stack[sp] = ctx.out_weight_sums.get(vid).copied().unwrap_or(0.0);
                    sp += 1;
                }
                VmInstr::LoadIter => {
                    stack[sp] = ctx.iter as f32;
                    sp += 1;
                }
                VmInstr::Unary(op) => {
                    let x = stack[sp - 1];
                    stack[sp - 1] = match op {
                        UnaryOp::Neg => -x,
                        UnaryOp::Abs => x.abs(),
                        UnaryOp::Sqrt => x.max(0.0).sqrt(),
                        UnaryOp::Exp => x.exp(),
                        UnaryOp::Ln => {
                            if x > 0.0 {
                                x.ln()
                            } else {
                                f32::NEG_INFINITY
                            }
                        }
                        UnaryOp::Log1p => (1.0 + x).max(1e-30).ln(),
                        UnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
                        UnaryOp::Tanh => x.tanh(),
                        UnaryOp::Relu => x.max(0.0),
                        UnaryOp::Sin => x.sin(),
                        UnaryOp::Cos => x.cos(),
                        UnaryOp::Floor => x.floor(),
                        UnaryOp::Ceil => x.ceil(),
                        UnaryOp::Recip => {
                            if x.abs() > 1e-30 {
                                1.0 / x
                            } else {
                                0.0
                            }
                        }
                        UnaryOp::Not => {
                            if x == 0.0 {
                                1.0
                            } else {
                                0.0
                            }
                        }
                    };
                }
                VmInstr::Binary(op) => {
                    sp -= 1;
                    let b = stack[sp];
                    let a = stack[sp - 1];
                    stack[sp - 1] = match op {
                        BinaryOp::Add => a + b,
                        BinaryOp::Sub => a - b,
                        BinaryOp::Mul => a * b,
                        BinaryOp::Div => {
                            if b.abs() > 1e-30 {
                                a / b
                            } else {
                                0.0
                            }
                        }
                        BinaryOp::Min => a.min(b),
                        BinaryOp::Max => a.max(b),
                        BinaryOp::Pow => a.powf(b),
                        BinaryOp::Mod => {
                            if b.abs() > 1e-30 {
                                a % b
                            } else {
                                0.0
                            }
                        }
                        BinaryOp::Eq => {
                            if (a - b).abs() <= 1e-6 {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        BinaryOp::Ne => {
                            if (a - b).abs() > 1e-6 {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        BinaryOp::Lt => {
                            if a < b {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        BinaryOp::Le => {
                            if a <= b {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        BinaryOp::Gt => {
                            if a > b {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        BinaryOp::Ge => {
                            if a >= b {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        BinaryOp::And => {
                            if a != 0.0 && b != 0.0 {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        BinaryOp::Or => {
                            if a != 0.0 || b != 0.0 {
                                1.0
                            } else {
                                0.0
                            }
                        }
                    };
                }
                VmInstr::Clamp => {
                    sp -= 2;
                    let hi = stack[sp + 1];
                    let lo = stack[sp];
                    let val = stack[sp - 1];
                    stack[sp - 1] = val.clamp(lo, hi);
                }
                VmInstr::JumpIfZero(skip) => {
                    sp -= 1;
                    if stack[sp] == 0.0 {
                        pc += skip as usize;
                    }
                }
                VmInstr::Jump(skip) => {
                    pc += skip as usize;
                }
            }
        }
        if sp > 0 { stack[0] } else { 0.0 }
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

#[inline]
fn l2_sq_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        s += d * d;
    }
    s
}

#[inline]
fn l1_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += (x - y).abs();
    }
    s
}

#[inline]
fn eval_raw_vec_pair(
    nodes: Option<&NodeFeatureTable>,
    u: usize,
    v: usize,
    f: fn(&[f32], &[f32]) -> f32,
) -> f32 {
    let Some(nt) = nodes else {
        return 0.0;
    };
    if let Some((d, ref raw)) = nt.raw_vectors {
        f(&raw[(u * d)..((u + 1) * d)], &raw[(v * d)..((v + 1) * d)])
    } else if let Some(ref nv) = nt.norm_vectors {
        let d = nv.dim;
        f(
            &nv.normalized_data[(u * d)..((u + 1) * d)],
            &nv.normalized_data[(v * d)..((v + 1) * d)],
        )
    } else {
        0.0
    }
}

#[inline]
fn sparse_intersection(nodes: Option<&NodeFeatureTable>, u: usize, v: usize) -> (f32, f32, f32) {
    let Some(nt) = nodes else {
        return (0.0, 0.0, 0.0);
    };
    let Some(ref fs) = nt.sparse_features else {
        return (0.0, 0.0, 0.0);
    };
    let su = &fs.indices[(fs.indptr[u] as usize)..(fs.indptr[u + 1] as usize)];
    let sv = &fs.indices[(fs.indptr[v] as usize)..(fs.indptr[v + 1] as usize)];
    let (mut i, mut j) = (0_usize, 0_usize);
    let mut inter = 0.0_f32;
    while i < su.len() && j < sv.len() {
        let a = su[i];
        let b = sv[j];
        if a == b {
            inter += fs.idf_weights[a as usize];
            i += 1;
            j += 1;
        } else if a < b {
            i += 1;
        } else {
            j += 1;
        }
    }
    (inter, fs.node_weight_sums[u], fs.node_weight_sums[v])
}

#[inline]
fn haversine_km(lat1_deg: f32, lon1_deg: f32, lat2_deg: f32, lon2_deg: f32) -> f32 {
    const EARTH_RADIUS_KM: f32 = 6_371.009;
    let dlat = (lat2_deg - lat1_deg).to_radians();
    let dlon = (lon2_deg - lon1_deg).to_radians();
    let lat1 = lat1_deg.to_radians();
    let lat2 = lat2_deg.to_radians();
    let sin_dlat = (0.5 * dlat).sin();
    let sin_dlon = (0.5 * dlon).sin();
    let a = sin_dlat * sin_dlat + lat1.cos() * lat2.cos() * sin_dlon * sin_dlon;
    2.0 * EARTH_RADIUS_KM * a.clamp(0.0, 1.0).sqrt().asin()
}
