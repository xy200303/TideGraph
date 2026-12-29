//! Serializable programmable expression AST (`KernelExpr`, `NodeSide`, `UnaryOp`, `BinaryOp`).

use serde::{Deserialize, Serialize};

/// Which endpoint of a candidate or existing edge $(u, v)$ an attribute refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeSide {
    /// Source / anchor vertex $u$.
    U,
    /// Target / incoming vertex $v$.
    V,
}

/// Unary mathematical and logical operations inside [`KernelExpr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnaryOp {
    Neg,
    Abs,
    Sqrt,
    Exp,
    Ln,
    Log1p,
    Sigmoid,
    Tanh,
    Relu,
    Sin,
    Cos,
    Floor,
    Ceil,
    Recip,
    Not,
}

/// Binary arithmetic, comparison, and boolean operations inside [`KernelExpr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    Pow,
    Mod,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

impl BinaryOp {
    #[inline]
    pub fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge
        )
    }
}

/// Serializable expression AST shared by custom graph construction (`EdgeKernelSpec`) and
/// programmable message passing (`PropagateSpec`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum KernelExpr {
    /// Scalar floating-point literal.
    Const {
        #[serde(alias = "value")]
        val: f32,
    },
    /// Read local register `slot` (`0..16`) bound by [`KernelExpr::Let`].
    Local { slot: u8 },
    /// Bind `value` into register `slot` (`0..16`) and evaluate `body`.
    Let {
        slot: u8,
        value: Box<KernelExpr>,
        body: Box<KernelExpr>,
    },
    /// Read a named vertex feature column (`f32`, `i64` timestamp/integer, boolean, or dictionary string ID).
    NodeAttr { side: NodeSide, col: String },
    /// Read coordinate `dim_idx` of a vertex's dense vector.
    VecElem { side: NodeSide, dim_idx: usize },

    // ---- Multi-modal pairwise primitives (for `EdgeKernelSpec` & `map_edges_kernel`) ----
    /// L2-normalized cosine similarity $\frac{\langle x_u, x_v \rangle}{\|x_u\|_2 \|x_v\|_2}$.
    SimCosine,
    /// Raw unnormalized inner product $\langle x_u, x_v \rangle$.
    VecDot,
    /// Euclidean distance $\|x_u - x_v\|_2$.
    VecL2,
    /// Manhattan distance $\|x_u - x_v\|_1$.
    VecL1,
    /// Gaussian RBF similarity $\exp(-\gamma \|x_u - x_v\|_2^2)$.
    VecRbf { gamma: f32 },
    /// Exact IDF-weighted (or unweighted) Jaccard similarity on sparse feature sets.
    SimJaccard,
    /// Szymkiewicz-Simpson overlap coefficient $\frac{w(A_u \cap A_v)}{\min(w(A_u), w(A_v))}$.
    SimOverlap,
    /// Sorensen-Dice coefficient $\frac{2 w(A_u \cap A_v)}{w(A_u) + w(A_v)}$.
    SimDice,
    /// Asymmetric Tversky similarity $\frac{w(A_u \cap A_v)}{w(A_u \cap A_v) + \alpha w(A_u \setminus A_v) + \beta w(A_v \setminus A_u)}$.
    SimTversky { alpha: f32, beta: f32 },
    /// Intersection weight / shared feature count $w(A_u \cap A_v)$.
    SharedFeatures,
    /// Great-circle Haversine distance in kilometers between `(u.lat, u.lon)` and `(v.lat, v.lon)`.
    DistHaversine { lat_col: String, lon_col: String },

    // ---- Message-passing & edge primitives (for `PropagateSpec` & `map_edges_kernel`) ----
    /// Read current vertex state for the active channel being propagated (`u` or `v`).
    CurrentState { side: NodeSide },
    /// Read current vertex state for an explicit channel index `channel`.
    State { side: NodeSide, channel: u16 },
    /// Read `init_state[v, current_channel]` (for residual / teleport updates).
    InitStateV,
    /// Aggregated incoming message value for vertex $v$ (`update_expr` only).
    Agg,
    /// `1.0` if vertex $v$ received at least one active message in this superstep, else `0.0`.
    HasMsg,
    /// Existing edge weight $w_{uv}$.
    EdgeWeight,
    /// Existing edge timestamp `ts_ms` (`i64` converted or compared exactly).
    EdgeTimestamp,
    /// Read a named extra Arrow edge property column.
    EdgeAttr { col: String },
    /// Unweighted out-degree of `u` or `v`.
    OutDegree { side: NodeSide },
    /// Unweighted in-degree of `u` or `v`.
    InDegree { side: NodeSide },
    /// Sum of outgoing edge weights of `u` or `v`.
    OutWeightSum { side: NodeSide },
    /// Current 0-based superstep iteration index as `f32`.
    Iter,

    // ---- Algebra & branching ----
    Unary {
        #[serde(alias = "unary_op", alias = "fn")]
        func: UnaryOp,
        arg: Box<KernelExpr>,
    },
    Binary {
        #[serde(alias = "bin_op", alias = "fn")]
        func: BinaryOp,
        lhs: Box<KernelExpr>,
        rhs: Box<KernelExpr>,
    },
    Clamp {
        val: Box<KernelExpr>,
        lo: Box<KernelExpr>,
        hi: Box<KernelExpr>,
    },
    Select {
        cond: Box<KernelExpr>,
        then_expr: Box<KernelExpr>,
        else_expr: Box<KernelExpr>,
    },
}

impl KernelExpr {
    pub fn constant(val: f32) -> Self {
        Self::Const { val }
    }

    pub fn node_attr(side: NodeSide, col: impl Into<String>) -> Self {
        Self::NodeAttr {
            side,
            col: col.into(),
        }
    }

    pub fn unary(func: UnaryOp, arg: Self) -> Self {
        Self::Unary {
            func,
            arg: Box::new(arg),
        }
    }

    pub fn binary(func: BinaryOp, lhs: Self, rhs: Self) -> Self {
        Self::Binary {
            func,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    pub fn select(cond: Self, then_expr: Self, else_expr: Self) -> Self {
        Self::Select {
            cond: Box::new(cond),
            then_expr: Box::new(then_expr),
            else_expr: Box::new(else_expr),
        }
    }

    pub fn clamp(val: Self, lo: Self, hi: Self) -> Self {
        Self::Clamp {
            val: Box::new(val),
            lo: Box::new(lo),
            hi: Box::new(hi),
        }
    }
}
