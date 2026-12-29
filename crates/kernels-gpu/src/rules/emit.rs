//! Runtime AST-to-WGSL expression transpiler (`emit_wgsl_expr_block`) for physical GPU shaders.

use tg_backend::{
    BinaryOp, EdgeFeatureTable, KernelExpr, MAX_KERNEL_LOCALS, NodeFeatureTable, NodeSide, UnaryOp,
};
use tg_core::{Error, Result};

/// Target shader context when lowering a [`KernelExpr`] into WGSL source code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WgslTargetKind {
    /// Pairwise edge construction shader (`u` in anchor tile, `v` in incoming tile).
    EdgePair,
    /// Per-edge message shader in `Graph::propagate`.
    PropagateMessage,
    /// Per-vertex state update shader in `Graph::propagate`.
    PropagateUpdate,
}

/// Shared WGSL helper functions (exact `u64`/`i64` two-word arithmetic, math intrinsics, Haversine).
pub const WGSL_KERNEL_PREAMBLE: &str = include_str!("shaders/preamble.wgsl");

/// Transpile a [`KernelExpr`] into a WGSL block writing its `f32` result to `out_var`
/// (assuming `var tg_loc: array<f32, 16>;` and standard node/vector/state buffer names in scope).
pub fn emit_wgsl_expr_block(
    expr: &KernelExpr,
    target: WgslTargetKind,
    nodes: Option<&NodeFeatureTable>,
    edges: Option<&EdgeFeatureTable>,
    out_var: &str,
) -> Result<String> {
    let mut stmts = String::with_capacity(256);
    let mut tmp_counter = 0_u32;
    let res = emit_wgsl_inner(expr, target, nodes, edges, &mut stmts, &mut tmp_counter)?;
    if stmts.is_empty() {
        return Ok(format!("    let {out_var}: f32 = {res};\n"));
    }
    let mut wrapped = format!("    var {out_var}: f32 = 0.0;\n    {{\n");
    wrapped.push_str(&stmts);
    wrapped.push_str(&format!("        {out_var} = {res};\n    }}\n"));
    Ok(wrapped)
}

fn format_wgsl_f32(v: f32) -> String {
    if v.is_nan() {
        "0.0".into()
    } else if v == f32::INFINITY {
        "3.402823e38".into()
    } else if v == f32::NEG_INFINITY {
        "-3.402823e38".into()
    } else {
        format!("{v:?}")
    }
}

fn wgsl_i64_pair_expr(
    expr: &KernelExpr,
    target: WgslTargetKind,
    nodes: Option<&NodeFeatureTable>,
    edges: Option<&EdgeFeatureTable>,
) -> Option<(String, String)> {
    match expr {
        KernelExpr::NodeAttr { side, col } => {
            let nt = nodes?;
            let (idx, _) = nt.find_i64_col(col)?;
            let vid = match side {
                NodeSide::U => "u_gid",
                NodeSide::V => "v_gid",
            };
            let base = format!("(({idx}u * params.num_nodes + {vid}) * 2u)");
            Some((
                format!("node_i64_cols[{base}]"),
                format!("node_i64_cols[{base} + 1u]"),
            ))
        }
        KernelExpr::EdgeTimestamp if target == WgslTargetKind::PropagateMessage => {
            let _ = edges;
            Some((
                "node_i64_cols[params.edge_ts_offset + edge_pos * 2u]".into(),
                "node_i64_cols[params.edge_ts_offset + edge_pos * 2u + 1u]".into(),
            ))
        }
        _ => None,
    }
}

fn emit_wgsl_inner(
    expr: &KernelExpr,
    target: WgslTargetKind,
    nodes: Option<&NodeFeatureTable>,
    edges: Option<&EdgeFeatureTable>,
    stmts: &mut String,
    tmp_id: &mut u32,
) -> Result<String> {
    match expr {
        KernelExpr::Const { val } => Ok(format_wgsl_f32(*val)),
        KernelExpr::Local { slot } => {
            if (*slot as usize) >= MAX_KERNEL_LOCALS {
                return Err(Error::InvalidArgument("local slot >= 16".into()));
            }
            Ok(format!("tg_loc[{}u]", slot))
        }
        KernelExpr::Let { slot, value, body } => {
            if (*slot as usize) >= MAX_KERNEL_LOCALS {
                return Err(Error::InvalidArgument("local slot >= 16".into()));
            }
            let v_expr = emit_wgsl_inner(value, target, nodes, edges, stmts, tmp_id)?;
            stmts.push_str(&format!("    tg_loc[{}u] = {v_expr};\n", slot));
            emit_wgsl_inner(body, target, nodes, edges, stmts, tmp_id)
        }
        KernelExpr::NodeAttr { side, col } => {
            let nt = nodes.ok_or_else(|| {
                Error::InvalidArgument(format!("missing NodeFeatureTable for column '{col}'"))
            })?;
            let vid = match side {
                NodeSide::U => "u_gid",
                NodeSide::V => "v_gid",
            };
            if let Some((idx, _)) = nt.find_f32_col(col) {
                Ok(format!("node_f32_cols[{idx}u * params.num_nodes + {vid}]"))
            } else if let Some((idx, _)) = nt.find_i64_col(col) {
                let base = format!("(({idx}u * params.num_nodes + {vid}) * 2u)");
                Ok(format!(
                    "tg_i64_to_f32(node_i64_cols[{base}], node_i64_cols[{base} + 1u])"
                ))
            } else {
                Err(Error::InvalidArgument(format!(
                    "unknown vertex column '{col}'"
                )))
            }
        }
        KernelExpr::VecElem { side, dim_idx } => {
            let vid = match side {
                NodeSide::U => "u_gid",
                NodeSide::V => "v_gid",
            };
            Ok(format!(
                "node_f32_cols[params.vec_offset + {vid} * params.vec_dim + {dim_idx}u]"
            ))
        }
        KernelExpr::SimCosine => {
            if target != WgslTargetKind::EdgePair {
                return Err(Error::BackendUnsupported {
                    backend: "gpu".into(),
                    algorithm: "propagate".into(),
                    reason: "SimCosine is an EdgePair primitive".into(),
                });
            }
            Ok("tg_pair_cosine(u_gid, v_gid)".into())
        }
        KernelExpr::VecDot => Ok("tg_pair_dot(u_gid, v_gid)".into()),
        KernelExpr::VecL2 => Ok("sqrt(tg_pair_l2_sq(u_gid, v_gid))".into()),
        KernelExpr::VecL1 => Ok("tg_pair_l1(u_gid, v_gid)".into()),
        KernelExpr::VecRbf { gamma } => Ok(format!(
            "exp(-{} * tg_pair_l2_sq(u_gid, v_gid))",
            format_wgsl_f32(*gamma)
        )),
        KernelExpr::SimJaccard => Ok("tg_pair_jaccard(u_gid, v_gid)".into()),
        KernelExpr::SimOverlap => Ok("tg_pair_overlap(u_gid, v_gid)".into()),
        KernelExpr::SimDice => Ok("tg_pair_dice(u_gid, v_gid)".into()),
        KernelExpr::SimTversky { alpha, beta } => Ok(format!(
            "tg_pair_tversky(u_gid, v_gid, {}, {})",
            format_wgsl_f32(*alpha),
            format_wgsl_f32(*beta)
        )),
        KernelExpr::SharedFeatures => Ok("tg_pair_shared_features(u_gid, v_gid)".into()),
        KernelExpr::DistHaversine { lat_col, lon_col } => {
            let nt = nodes.ok_or_else(|| {
                Error::InvalidArgument("DistHaversine requires NodeFeatureTable".into())
            })?;
            let (lat_i, _) = nt.find_f32_col(lat_col).ok_or_else(|| {
                Error::InvalidArgument(format!("missing f32 column '{lat_col}'"))
            })?;
            let (lon_i, _) = nt.find_f32_col(lon_col).ok_or_else(|| {
                Error::InvalidArgument(format!("missing f32 column '{lon_col}'"))
            })?;
            Ok(format!(
                "tg_haversine_km(node_f32_cols[{lat_i}u * params.num_nodes + u_gid], node_f32_cols[{lon_i}u * params.num_nodes + u_gid], node_f32_cols[{lat_i}u * params.num_nodes + v_gid], node_f32_cols[{lon_i}u * params.num_nodes + v_gid])"
            ))
        }
        KernelExpr::CurrentState { side } => {
            let s_idx = match side {
                NodeSide::U => "u_state_idx",
                NodeSide::V => "v_state_idx",
            };
            Ok(format!("cur_states[{s_idx} * params.channels + cur_ch]"))
        }
        KernelExpr::State { side, channel } => {
            let s_idx = match side {
                NodeSide::U => "u_state_idx",
                NodeSide::V => "v_state_idx",
            };
            Ok(format!("cur_states[{s_idx} * params.channels + {channel}u]"))
        }
        KernelExpr::InitStateV => Ok("init_states[v_init_idx * params.channels + cur_ch]".into()),
        KernelExpr::Agg => Ok("agg_val".into()),
        KernelExpr::HasMsg => Ok("has_msg_f32".into()),
        KernelExpr::EdgeWeight => Ok("edge_w".into()),
        KernelExpr::EdgeTimestamp => Ok(
            "tg_i64_to_f32(node_i64_cols[params.edge_ts_offset + edge_pos * 2u], node_i64_cols[params.edge_ts_offset + edge_pos * 2u + 1u])".into(),
        ),
        KernelExpr::EdgeAttr { col } => {
            let et = edges.ok_or_else(|| {
                Error::InvalidArgument(format!("missing edge property column '{col}'"))
            })?;
            let (idx, _) = et
                .find_f32_col(col)
                .ok_or_else(|| Error::InvalidArgument(format!("unknown edge column '{col}'")))?;
            let col_slot = idx + 1;
            Ok(format!("edge_f32_cols[{col_slot}u * params.num_edges + edge_pos]"))
        }
        KernelExpr::OutDegree { side } => {
            let vid = match side {
                NodeSide::U => "u_gid",
                NodeSide::V => "v_gid",
            };
            Ok(format!("node_f32_cols[params.deg_offset + {vid} * 3u]"))
        }
        KernelExpr::InDegree { side } => {
            let vid = match side {
                NodeSide::U => "u_gid",
                NodeSide::V => "v_gid",
            };
            Ok(format!("node_f32_cols[params.deg_offset + {vid} * 3u + 1u]"))
        }
        KernelExpr::OutWeightSum { side } => {
            let vid = match side {
                NodeSide::U => "u_gid",
                NodeSide::V => "v_gid",
            };
            Ok(format!("node_f32_cols[params.deg_offset + {vid} * 3u + 2u]"))
        }
        KernelExpr::Iter => Ok("f32(params.iter)".into()),
        KernelExpr::Unary { func, arg } => {
            let a = emit_wgsl_inner(arg, target, nodes, edges, stmts, tmp_id)?;
            let code = match func {
                UnaryOp::Neg => format!("(-({a}))"),
                UnaryOp::Abs => format!("abs({a})"),
                UnaryOp::Sqrt => format!("sqrt(max({a}, 0.0))"),
                UnaryOp::Exp => format!("exp({a})"),
                UnaryOp::Ln => format!("tg_safe_ln({a})"),
                UnaryOp::Log1p => format!("log(max(1.0 + ({a}), 1e-30))"),
                UnaryOp::Sigmoid => format!("(1.0 / (1.0 + exp(-({a}))))"),
                UnaryOp::Tanh => format!("tanh({a})"),
                UnaryOp::Relu => format!("max({a}, 0.0)"),
                UnaryOp::Sin => format!("sin({a})"),
                UnaryOp::Cos => format!("cos({a})"),
                UnaryOp::Floor => format!("floor({a})"),
                UnaryOp::Ceil => format!("ceil({a})"),
                UnaryOp::Recip => format!("tg_safe_div(1.0, {a})"),
                UnaryOp::Not => format!("select(0.0, 1.0, ({a}) == 0.0)"),
            };
            Ok(code)
        }
        KernelExpr::Binary { func, lhs, rhs } => {
            if let (Some((al, ah)), Some((bl, bh))) = (
                wgsl_i64_pair_expr(lhs, target, nodes, edges),
                wgsl_i64_pair_expr(rhs, target, nodes, edges),
            ) {
                let cmp_code = match func {
                    BinaryOp::Eq => Some(0_u32),
                    BinaryOp::Ne => Some(1),
                    BinaryOp::Lt => Some(2),
                    BinaryOp::Le => Some(3),
                    BinaryOp::Gt => Some(4),
                    BinaryOp::Ge => Some(5),
                    _ => None,
                };
                if let Some(op_u) = cmp_code {
                    return Ok(format!("tg_i64_cmp({op_u}u, {al}, {ah}, {bl}, {bh})"));
                }
                if *func == BinaryOp::Sub {
                    return Ok(format!("tg_i64_sub_f32({al}, {ah}, {bl}, {bh})"));
                }
            }
            let a = emit_wgsl_inner(lhs, target, nodes, edges, stmts, tmp_id)?;
            let b = emit_wgsl_inner(rhs, target, nodes, edges, stmts, tmp_id)?;
            let code = match func {
                BinaryOp::Add => format!("(({a}) + ({b}))"),
                BinaryOp::Sub => format!("(({a}) - ({b}))"),
                BinaryOp::Mul => format!("(({a}) * ({b}))"),
                BinaryOp::Div => format!("tg_safe_div({a}, {b})"),
                BinaryOp::Min => format!("min({a}, {b})"),
                BinaryOp::Max => format!("max({a}, {b})"),
                BinaryOp::Pow => format!("pow(max({a}, 0.0), {b})"),
                BinaryOp::Mod => format!("tg_safe_mod({a}, {b})"),
                BinaryOp::Eq => format!("select(0.0, 1.0, abs(({a}) - ({b})) <= 1e-6)"),
                BinaryOp::Ne => format!("select(0.0, 1.0, abs(({a}) - ({b})) > 1e-6)"),
                BinaryOp::Lt => format!("select(0.0, 1.0, ({a}) < ({b}))"),
                BinaryOp::Le => format!("select(0.0, 1.0, ({a}) <= ({b}))"),
                BinaryOp::Gt => format!("select(0.0, 1.0, ({a}) > ({b}))"),
                BinaryOp::Ge => format!("select(0.0, 1.0, ({a}) >= ({b}))"),
                BinaryOp::And => format!("select(0.0, 1.0, (({a}) != 0.0) && (({b}) != 0.0))"),
                BinaryOp::Or => format!("select(0.0, 1.0, (({a}) != 0.0) || (({b}) != 0.0))"),
            };
            Ok(code)
        }
        KernelExpr::Clamp { val, lo, hi } => {
            let v = emit_wgsl_inner(val, target, nodes, edges, stmts, tmp_id)?;
            let l = emit_wgsl_inner(lo, target, nodes, edges, stmts, tmp_id)?;
            let h = emit_wgsl_inner(hi, target, nodes, edges, stmts, tmp_id)?;
            Ok(format!("clamp({v}, {l}, {h})"))
        }
        KernelExpr::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            let c = emit_wgsl_inner(cond, target, nodes, edges, stmts, tmp_id)?;
            let out_t = {
                let id = *tmp_id;
                *tmp_id += 1;
                format!("_t{id}")
            };
            stmts.push_str(&format!("    var {out_t}: f32 = 0.0;\n"));
            stmts.push_str(&format!("    if (({c}) != 0.0) {{\n"));
            let mut then_stmts = String::new();
            let tv = emit_wgsl_inner(then_expr, target, nodes, edges, &mut then_stmts, tmp_id)?;
            for line in then_stmts.lines() {
                stmts.push_str("    ");
                stmts.push_str(line);
                stmts.push('\n');
            }
            stmts.push_str(&format!("        {out_t} = {tv};\n    }} else {{\n"));
            let mut else_stmts = String::new();
            let ev = emit_wgsl_inner(else_expr, target, nodes, edges, &mut else_stmts, tmp_id)?;
            for line in else_stmts.lines() {
                stmts.push_str("    ");
                stmts.push_str(line);
                stmts.push('\n');
            }
            stmts.push_str(&format!("        {out_t} = {ev};\n    }}\n"));
            Ok(out_t)
        }
    }
}
