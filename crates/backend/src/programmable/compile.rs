//! Flat stack-VM bytecode instruction set and single-pass expression compiler (`CompiledExpr`).

use super::validate::check_expression;
use super::{
    BinaryOp, EdgeFeatureTable, KernelExpr, MAX_KERNEL_LOCALS, NodeFeatureTable, NodeSide, UnaryOp,
};
use tg_core::{Error, Result};

#[derive(Debug, Clone, Copy)]
pub(super) enum I64Operand {
    NodeCol { side: NodeSide, idx: u16 },
    EdgeTs,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum VmInstr {
    PushConst(f32),
    LoadLocal(u8),
    StoreLocalPop(u8),
    LoadNodeF32 {
        side: NodeSide,
        idx: u16,
    },
    LoadNodeI64AsF32 {
        side: NodeSide,
        idx: u16,
    },
    LoadVecElem {
        side: NodeSide,
        dim_idx: u32,
    },
    CmpI64 {
        op: BinaryOp,
        lhs: I64Operand,
        rhs: I64Operand,
    },
    SubI64ToF32 {
        lhs: I64Operand,
        rhs: I64Operand,
    },
    SimCosine,
    VecDot,
    VecL2,
    VecL1,
    VecRbf(f32),
    SimJaccard,
    SimOverlap,
    SimDice,
    SimTversky {
        alpha: f32,
        beta: f32,
    },
    SharedFeatures,
    DistHaversineF32 {
        lat_idx: u16,
        lon_idx: u16,
    },
    LoadCurrentState(NodeSide),
    LoadState {
        side: NodeSide,
        channel: u16,
    },
    LoadInitStateV,
    LoadAgg,
    LoadHasMsg,
    LoadEdgeWeight,
    LoadEdgeTimestampF32,
    LoadEdgeF32(u16),
    LoadOutDegree(NodeSide),
    LoadInDegree(NodeSide),
    LoadOutWeightSum(NodeSide),
    LoadIter,
    Unary(UnaryOp),
    Binary(BinaryOp),
    Clamp,
    /// Jump forward `skip` instructions if top-of-stack (popped) is `0.0`.
    JumpIfZero(u16),
    /// Unconditional forward jump `skip` instructions.
    Jump(u16),
}

/// Flat zero-allocation compiled bytecode program for [`KernelExpr`].
#[derive(Debug, Clone)]
pub struct CompiledExpr {
    pub(super) instrs: Vec<VmInstr>,
    pub(super) uses_sparse_features: bool,
    pub(super) uses_dense_vectors: bool,
}

impl CompiledExpr {
    // At most two opcodes per syntax node (Select), plus capacity growth
    // including the old allocation. A predicate and weight start at 32 each.
    pub(crate) fn rule_program_bytes(expressions: usize) -> usize {
        (64 + 6 * expressions) * size_of::<VmInstr>()
    }

    pub fn uses_sparse_features(&self) -> bool {
        self.uses_sparse_features
    }

    pub fn uses_dense_vectors(&self) -> bool {
        self.uses_dense_vectors
    }

    /// Compile and validate a [`KernelExpr`] against optional node and edge schemas.
    pub fn compile(
        expr: &KernelExpr,
        nodes: Option<&NodeFeatureTable>,
        edges: Option<&EdgeFeatureTable>,
    ) -> Result<Self> {
        check_expression(expr)?;
        let mut c = Self {
            instrs: Vec::with_capacity(32),
            uses_sparse_features: false,
            uses_dense_vectors: false,
        };
        c.emit(expr, nodes, edges)?;
        crate::RuleWork::compiled();
        Ok(c)
    }

    fn try_i64_operand(
        expr: &KernelExpr,
        nodes: Option<&NodeFeatureTable>,
        edges: Option<&EdgeFeatureTable>,
    ) -> Option<I64Operand> {
        match expr {
            KernelExpr::NodeAttr { side, col } => {
                let nt = nodes?;
                let (idx, _) = nt.find_i64_col(col)?;
                Some(I64Operand::NodeCol {
                    side: *side,
                    idx: idx as u16,
                })
            }
            KernelExpr::EdgeTimestamp => {
                let _ = edges;
                Some(I64Operand::EdgeTs)
            }
            _ => None,
        }
    }

    fn emit(
        &mut self,
        expr: &KernelExpr,
        nodes: Option<&NodeFeatureTable>,
        edges: Option<&EdgeFeatureTable>,
    ) -> Result<()> {
        match expr {
            KernelExpr::Const { val } => self.instrs.push(VmInstr::PushConst(*val)),
            KernelExpr::Local { slot } => {
                if (*slot as usize) >= MAX_KERNEL_LOCALS {
                    return Err(Error::InvalidArgument(format!(
                        "local register slot {} exceeds MAX_KERNEL_LOCALS ({})",
                        slot, MAX_KERNEL_LOCALS
                    )));
                }
                self.instrs.push(VmInstr::LoadLocal(*slot));
            }
            KernelExpr::Let { slot, value, body } => {
                if (*slot as usize) >= MAX_KERNEL_LOCALS {
                    return Err(Error::InvalidArgument(format!(
                        "local register slot {} exceeds MAX_KERNEL_LOCALS ({})",
                        slot, MAX_KERNEL_LOCALS
                    )));
                }
                self.emit(value, nodes, edges)?;
                self.instrs.push(VmInstr::StoreLocalPop(*slot));
                self.emit(body, nodes, edges)?;
            }
            KernelExpr::NodeAttr { side, col } => {
                let nt = nodes.ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "KernelExpr references vertex column '{}' but no NodeFeatureTable was provided",
                        col
                    ))
                })?;
                if let Some((idx, _)) = nt.find_f32_col(col) {
                    self.instrs.push(VmInstr::LoadNodeF32 {
                        side: *side,
                        idx: idx as u16,
                    });
                } else if let Some((idx, _)) = nt.find_i64_col(col) {
                    self.instrs.push(VmInstr::LoadNodeI64AsF32 {
                        side: *side,
                        idx: idx as u16,
                    });
                } else {
                    return Err(Error::InvalidArgument(format!(
                        "unknown vertex column '{}' in NodeFeatureTable",
                        col
                    )));
                }
            }
            KernelExpr::VecElem { side, dim_idx } => {
                self.uses_dense_vectors = true;
                self.instrs.push(VmInstr::LoadVecElem {
                    side: *side,
                    dim_idx: *dim_idx as u32,
                });
            }
            KernelExpr::SimCosine => {
                self.uses_dense_vectors = true;
                self.instrs.push(VmInstr::SimCosine);
            }
            KernelExpr::VecDot => {
                self.uses_dense_vectors = true;
                self.instrs.push(VmInstr::VecDot);
            }
            KernelExpr::VecL2 => {
                self.uses_dense_vectors = true;
                self.instrs.push(VmInstr::VecL2);
            }
            KernelExpr::VecL1 => {
                self.uses_dense_vectors = true;
                self.instrs.push(VmInstr::VecL1);
            }
            KernelExpr::VecRbf { gamma } => {
                self.uses_dense_vectors = true;
                self.instrs.push(VmInstr::VecRbf(*gamma));
            }
            KernelExpr::SimJaccard => {
                self.uses_sparse_features = true;
                self.instrs.push(VmInstr::SimJaccard);
            }
            KernelExpr::SimOverlap => {
                self.uses_sparse_features = true;
                self.instrs.push(VmInstr::SimOverlap);
            }
            KernelExpr::SimDice => {
                self.uses_sparse_features = true;
                self.instrs.push(VmInstr::SimDice);
            }
            KernelExpr::SimTversky { alpha, beta } => {
                self.uses_sparse_features = true;
                self.instrs.push(VmInstr::SimTversky {
                    alpha: *alpha,
                    beta: *beta,
                });
            }
            KernelExpr::SharedFeatures => {
                self.uses_sparse_features = true;
                self.instrs.push(VmInstr::SharedFeatures);
            }
            KernelExpr::DistHaversine { lat_col, lon_col } => {
                let nt = nodes.ok_or_else(|| {
                    Error::InvalidArgument("DistHaversine requires a NodeFeatureTable".into())
                })?;
                let (lat_idx, _) = nt.find_f32_col(lat_col).ok_or_else(|| {
                    Error::InvalidArgument(format!("missing f32 latitude column '{}'", lat_col))
                })?;
                let (lon_idx, _) = nt.find_f32_col(lon_col).ok_or_else(|| {
                    Error::InvalidArgument(format!("missing f32 longitude column '{}'", lon_col))
                })?;
                self.instrs.push(VmInstr::DistHaversineF32 {
                    lat_idx: lat_idx as u16,
                    lon_idx: lon_idx as u16,
                });
            }
            KernelExpr::CurrentState { side } => {
                self.instrs.push(VmInstr::LoadCurrentState(*side));
            }
            KernelExpr::State { side, channel } => {
                self.instrs.push(VmInstr::LoadState {
                    side: *side,
                    channel: *channel,
                });
            }
            KernelExpr::InitStateV => self.instrs.push(VmInstr::LoadInitStateV),
            KernelExpr::Agg => self.instrs.push(VmInstr::LoadAgg),
            KernelExpr::HasMsg => self.instrs.push(VmInstr::LoadHasMsg),
            KernelExpr::EdgeWeight => self.instrs.push(VmInstr::LoadEdgeWeight),
            KernelExpr::EdgeTimestamp => self.instrs.push(VmInstr::LoadEdgeTimestampF32),
            KernelExpr::EdgeAttr { col } => {
                let et = edges.ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "KernelExpr references edge column '{}' but graph has no edge properties",
                        col
                    ))
                })?;
                let (idx, _) = et.find_f32_col(col).ok_or_else(|| {
                    Error::InvalidArgument(format!("unknown edge property column '{}'", col))
                })?;
                self.instrs.push(VmInstr::LoadEdgeF32(idx as u16));
            }
            KernelExpr::OutDegree { side } => self.instrs.push(VmInstr::LoadOutDegree(*side)),
            KernelExpr::InDegree { side } => self.instrs.push(VmInstr::LoadInDegree(*side)),
            KernelExpr::OutWeightSum { side } => {
                self.instrs.push(VmInstr::LoadOutWeightSum(*side));
            }
            KernelExpr::Iter => self.instrs.push(VmInstr::LoadIter),
            KernelExpr::Unary { func, arg } => {
                self.emit(arg, nodes, edges)?;
                self.instrs.push(VmInstr::Unary(*func));
            }
            KernelExpr::Binary { func, lhs, rhs } => {
                // Exact 64-bit fast path for `i64` timestamps & dictionary string IDs:
                if let (Some(op_l), Some(op_r)) = (
                    Self::try_i64_operand(lhs, nodes, edges),
                    Self::try_i64_operand(rhs, nodes, edges),
                ) {
                    if func.is_comparison() {
                        self.instrs.push(VmInstr::CmpI64 {
                            op: *func,
                            lhs: op_l,
                            rhs: op_r,
                        });
                        return Ok(());
                    }
                    if *func == BinaryOp::Sub {
                        self.instrs.push(VmInstr::SubI64ToF32 {
                            lhs: op_l,
                            rhs: op_r,
                        });
                        return Ok(());
                    }
                }
                self.emit(lhs, nodes, edges)?;
                self.emit(rhs, nodes, edges)?;
                self.instrs.push(VmInstr::Binary(*func));
            }
            KernelExpr::Clamp { val, lo, hi } => {
                self.emit(val, nodes, edges)?;
                self.emit(lo, nodes, edges)?;
                self.emit(hi, nodes, edges)?;
                self.instrs.push(VmInstr::Clamp);
            }
            KernelExpr::Select {
                cond,
                then_expr,
                else_expr,
            } => {
                self.emit(cond, nodes, edges)?;
                let jz_pos = self.instrs.len();
                self.instrs.push(VmInstr::JumpIfZero(0));
                self.emit(then_expr, nodes, edges)?;
                let jmp_pos = self.instrs.len();
                self.instrs.push(VmInstr::Jump(0));
                let else_start = self.instrs.len();
                self.emit(else_expr, nodes, edges)?;
                let end_pos = self.instrs.len();
                self.instrs[jz_pos] = VmInstr::JumpIfZero((else_start - jz_pos - 1) as u16);
                self.instrs[jmp_pos] = VmInstr::Jump((end_pos - jmp_pos - 1) as u16);
            }
        }
        Ok(())
    }
}
