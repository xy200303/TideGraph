//! Programmable edge-construction & message-passing kernel IR, flat stack-VM bytecode compiler,
//! runtime WGSL shader source generator, [`NodeFeatureTable`], [`EdgeFeatureTable`],
//! [`EdgeKernelSpec`], [`PropagateSpec`], and [`ImplicitFeatureMap`].
//!
//! Designed so a single serializable AST ([`KernelExpr`], compilable from Python `@tg.edge_kernel` /
//! `@tg.message_kernel`, Rust builders, or JSON over C-ABI) executes identically across:
//! 1. Multi-core Rayon CPU stack-VM (zero heap allocation inside hot loops),
//! 2. Runtime-compiled physical GPU WGSL compute shaders (`wgpu`), and
//! 3. Remote `tidegraphd` distributed workers over `Apache Arrow Flight` `DoExchange` streams (zero Python dependency on workers).

use std::collections::HashMap;
use std::sync::Arc;

use ahash::AHashMap;
use arrow_array::{
    Array, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
    LargeStringArray, RecordBatch, StringArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, TimeUnit};
use serde::{Deserialize, Serialize};
use tg_core::{BipartiteFeatureSet, DenseVectorSet, Error, Result};

/// Maximum number of local `Let` register slots per compiled [`KernelExpr`].
pub const MAX_KERNEL_LOCALS: usize = 16;
/// Fixed evaluation stack capacity per thread (zero heap allocation during evaluation).
pub const MAX_VM_STACK: usize = 48;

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

/// Candidate pair generation strategy reducing $O(N^2)$ pairwise evaluation to near-linear $O(N \cdot B)$.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CandidateBlocking {
    /// Evaluate all $N \times (N - 1)$ ordered pairs in cache-friendly tiles.
    #[default]
    AllPairs,
    /// Only pair vertices sharing an identical value in `col` (exact hash/category blocking).
    BucketBy { col: String },
    /// Sort vertices by numeric/timestamp `col` and pair vertices within `window` (`0 <= col[v] - col[u] <= window`
    /// when `forward_only` is `true`, or `|col[v] - col[u]| <= window` when `false`).
    WindowBy {
        col: String,
        window: f64,
        #[serde(default = "default_true")]
        forward_only: bool,
    },
    /// Inverted-index hyperedge blocking over sparse features: only pair vertices sharing $\ge \text{min\_shared}$ features.
    SharedFeatures {
        #[serde(default = "default_one_u32")]
        min_shared: u32,
    },
    /// Multi-table random hyperplane LSH blocking over dense embeddings.
    SimHashLsh {
        #[serde(default = "default_lsh_tables")]
        num_tables: usize,
        #[serde(default = "default_lsh_bits")]
        bits_per_table: usize,
        #[serde(default = "default_lsh_seed")]
        seed: u64,
    },
}

fn default_true() -> bool {
    true
}
fn default_one_u32() -> u32 {
    1
}
fn default_lsh_tables() -> usize {
    4
}
fn default_lsh_bits() -> usize {
    10
}
fn default_lsh_seed() -> u64 {
    0x517C_C1B7_2722_0A95
}

/// Output edge orientation when candidate pair $(u, v)$ passes `where_expr` and `threshold_tau`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeDirectionMode {
    /// Emit directed edge $u \to v$.
    #[default]
    Forward,
    /// Emit reversed directed edge $v \to u$ (useful with `WindowBy { forward_only: true }` for `new -> old` citation edges).
    Reverse,
    /// Emit symmetric undirected edges $u \to v$ and $v \to u$.
    Undirected,
}

/// Complete specification for programmable feature-driven graph construction or edge refinement.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EdgeKernelSpec {
    #[serde(deserialize_with = "crate::rules::decode_version")]
    pub ir_version: u16,
    /// Optional early-exit filter predicate (`0.0` = skip pair, non-zero = keep).
    #[serde(default)]
    pub where_expr: Option<KernelExpr>,
    /// Edge weight formula evaluated for surviving pairs.
    pub weight_expr: KernelExpr,
    /// Additional named `Float32` Arrow edge property columns materialized on surviving Top-$K$ edges.
    #[serde(default)]
    pub edge_attrs: Vec<(String, KernelExpr)>,
    /// Pre-filter blocking index (`AllPairs`, `BucketBy`, `WindowBy`, `SharedFeatures`, `SimHashLsh`).
    #[serde(default)]
    pub blocking: CandidateBlocking,
    /// Directed/undirected orientation of emitted edges.
    #[serde(default)]
    pub direction: EdgeDirectionMode,
    /// Maximum highest-weight outgoing neighbors retained per vertex (`0` = keep all above `threshold_tau`).
    #[serde(default = "default_topk")]
    pub top_k: usize,
    /// Minimum weight threshold $\tau$ (`weight >= threshold_tau`).
    #[serde(default = "default_tau")]
    pub threshold_tau: f32,
    /// Tile size for tiled `AllPairs` CPU/GPU sweeps.
    #[serde(default = "default_tile_nodes")]
    pub tile_nodes: usize,
}

fn default_topk() -> usize {
    32
}
fn default_tau() -> f32 {
    0.0
}
fn default_tile_nodes() -> usize {
    4096
}

impl EdgeKernelSpec {
    pub fn new(weight_expr: KernelExpr) -> Self {
        Self {
            ir_version: crate::RULE_IR_VERSION,
            where_expr: None,
            weight_expr,
            edge_attrs: Vec::new(),
            blocking: CandidateBlocking::AllPairs,
            direction: EdgeDirectionMode::Forward,
            top_k: 32,
            threshold_tau: 0.0,
            tile_nodes: 4096,
        }
    }

    pub fn with_where(mut self, pred: KernelExpr) -> Self {
        self.where_expr = Some(pred);
        self
    }

    pub fn with_edge_attr(mut self, name: impl Into<String>, expr: KernelExpr) -> Self {
        self.edge_attrs.push((name.into(), expr));
        self
    }

    pub fn with_blocking(mut self, blocking: CandidateBlocking) -> Self {
        self.blocking = blocking;
        self
    }

    pub fn with_direction(mut self, direction: EdgeDirectionMode) -> Self {
        self.direction = direction;
        self
    }

    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    pub fn with_threshold_tau(mut self, tau: f32) -> Self {
        self.threshold_tau = tau;
        self
    }

    pub fn with_tile_nodes(mut self, tile_nodes: usize) -> Self {
        self.tile_nodes = tile_nodes.max(1);
        self
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    pub fn from_json(raw: &str) -> Result<Self> {
        serde_json::from_str(raw)
            .map_err(|err| Error::InvalidArgument(format!("invalid rule: {err}")))
    }
}

/// Associative & commutative neighborhood message reducer for [`PropagateSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PropagateReduceOp {
    /// $\sum m$ (identity `0.0`).
    #[default]
    Sum,
    /// Arithmetic mean $\frac{1}{k}\sum m$ (`0.0` when $k = 0$).
    Mean,
    /// $\max m$ (identity $-\infty$; e.g. `Max-Min` widest bottleneck path).
    Max,
    /// $\min m$ (identity $+\infty$; e.g. generalized SSSP / temporal earliest-arrival path).
    Min,
    /// $\prod m$ (identity `1.0`; e.g. reliability product).
    Prod,
    /// Probabilistic OR-gate $1 - \prod (1 - \text{clamp}(m, 0, 1))$ via associative $a \oplus b = a + b - ab$ (identity `0.0`).
    NoisyOr,
}

impl PropagateReduceOp {
    #[inline]
    pub fn identity(self) -> f32 {
        match self {
            Self::Sum | Self::Mean | Self::NoisyOr => 0.0,
            Self::Max => f32::NEG_INFINITY,
            Self::Min => f32::INFINITY,
            Self::Prod => 1.0,
        }
    }

    #[inline]
    pub fn combine(self, acc: f32, msg: f32) -> f32 {
        match self {
            Self::Sum | Self::Mean => acc + msg,
            Self::Max => acc.max(msg),
            Self::Min => acc.min(msg),
            Self::Prod => acc * msg,
            Self::NoisyOr => {
                let p = msg.clamp(0.0, 1.0);
                acc + p - acc * p
            }
        }
    }
}

/// Direction along which messages travel in [`PropagateSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PropagateDirection {
    /// Messages flow along directed edges $u \to v$ (target $v$ pulls from incoming sources $u$).
    #[default]
    OutToIn,
    /// Messages flow reverse along outgoing edges (source $v$ pulls from its outgoing targets $u$).
    InToOut,
    /// Messages flow across symmetrized undirected neighborhoods ($\max(w_{uv}, w_{vu})$).
    Undirected,
}

/// Specification for synchronous programmable message passing / generalized semiring (`Graph::propagate`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PropagateSpec {
    #[serde(deserialize_with = "crate::rules::decode_version")]
    pub ir_version: u16,
    /// Number of state channels per vertex (`>= 1`; `1` = scalar vector, `C > 1` = multi-channel GNN matrix `num_nodes * C`).
    #[serde(default = "default_one_usize")]
    pub channels: usize,
    /// Flattened initial vertex state (`length == num_nodes * channels`, row-major `[v * channels + c]`).
    #[serde(default)]
    pub init_state: Vec<f32>,
    /// Optional vertex feature columns accessible via `NodeAttr` inside `active_expr`, `message_expr`, and `update_expr`.
    #[serde(default)]
    pub node_features: Option<NodeFeatureTable>,
    /// Traversal orientation (`OutToIn`, `InToOut`, or `Undirected`).
    #[serde(default)]
    pub direction: PropagateDirection,
    /// Optional edge activation predicate (e.g. temporal causality `e.ts_ms >= u.state`); `0.0` skips the edge.
    #[serde(default)]
    pub active_expr: Option<KernelExpr>,
    /// Per-edge message formula $m_{u \to v}$.
    pub message_expr: KernelExpr,
    /// Associative reducer combining active incoming messages at $v$.
    #[serde(default)]
    pub reduce_op: PropagateReduceOp,
    /// Per-vertex state update formula mapping `(CurrentState(V), Agg, HasMsg, InitStateV, ...)` to next state.
    #[serde(default = "default_update_expr")]
    pub update_expr: KernelExpr,
    /// Maximum synchronous supersteps (`>= 1`).
    #[serde(default = "default_max_iters")]
    pub max_iters: u32,
    /// L1 convergence tolerance ($\sum |h^{(t+1)} - h^{(t)}| \le \text{tol\_l1}$ stops early).
    #[serde(default = "default_tol")]
    pub tol_l1: f32,
}

fn default_one_usize() -> usize {
    1
}
fn default_update_expr() -> KernelExpr {
    KernelExpr::Agg
}
fn default_max_iters() -> u32 {
    30
}
fn default_tol() -> f32 {
    1e-6
}

impl PropagateSpec {
    /// Clone the rule and execution options without copying any vertex rows.
    pub fn without_inputs(&self) -> Self {
        Self {
            init_state: Vec::new(),
            node_features: None,
            active_expr: self.active_expr.clone(),
            message_expr: self.message_expr.clone(),
            update_expr: self.update_expr.clone(),
            ..*self
        }
    }

    pub fn new(init_state: Vec<f32>, message_expr: KernelExpr) -> Self {
        Self {
            ir_version: crate::RULE_IR_VERSION,
            channels: 1,
            init_state,
            node_features: None,
            direction: PropagateDirection::OutToIn,
            active_expr: None,
            message_expr,
            reduce_op: PropagateReduceOp::Sum,
            update_expr: KernelExpr::Agg,
            max_iters: 30,
            tol_l1: 1e-6,
        }
    }

    pub fn with_channels(mut self, channels: usize) -> Self {
        self.channels = channels.max(1);
        self
    }

    pub fn with_node_features(mut self, table: NodeFeatureTable) -> Self {
        self.node_features = Some(table);
        self
    }

    pub fn with_direction(mut self, dir: PropagateDirection) -> Self {
        self.direction = dir;
        self
    }

    pub fn with_active_expr(mut self, pred: KernelExpr) -> Self {
        self.active_expr = Some(pred);
        self
    }

    pub fn with_reduce_op(mut self, op: PropagateReduceOp) -> Self {
        self.reduce_op = op;
        self
    }

    pub fn with_update_expr(mut self, expr: KernelExpr) -> Self {
        self.update_expr = expr;
        self
    }

    pub fn with_max_iters(mut self, max_iters: u32) -> Self {
        self.max_iters = max_iters.max(1);
        self
    }

    pub fn with_tol_l1(mut self, tol_l1: f32) -> Self {
        self.tol_l1 = tol_l1;
        self
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    pub fn from_json(raw: &str) -> Result<Self> {
        serde_json::from_str(raw)
            .map_err(|err| Error::InvalidArgument(format!("invalid rule: {err}")))
    }
}

/// Output of [`PropagateSpec`] execution across CPU, GPU, out-of-core, or distributed backends.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropagateResult {
    /// Converged row-major vertex states (`length == num_nodes * channels`).
    pub states: Vec<f32>,
    /// State channels per vertex.
    pub channels: usize,
    /// Number of supersteps executed.
    pub iterations: u32,
    /// Final global L1 residual $\sum |h^{(t)} - h^{(t-1)}|$.
    pub residual_l1: f32,
}

/// Feature transformation applied to factor matrices of an implicit graph.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ImplicitFeatureMap {
    /// Use raw factor rows directly (must be non-negative for Markov random-walk normalization).
    #[default]
    Identity,
    /// Clamp negative entries to zero ($\max(0, x)$) and L2-normalize each row.
    ReluNormalized,
    /// Non-negative shifted cosine feature map $\tilde{\phi}_u = [\frac{1}{\sqrt{2}}, \frac{x_u}{\sqrt{2}\|x_u\|_2}]$
    /// so $\tilde{\phi}_u^\top \tilde{\psi}_v = \frac{1 + \cos(x_u, x_v)}{2} \in [0, 1]$!
    ShiftedCosine,
    /// Positive Random Features (FAVOR+ / Performer) approximating $\exp(\gamma \langle x_u, x_v \rangle)$ or RBF kernel in $O(N \cdot M)$.
    PositiveRandomRbf {
        out_dim: usize,
        gamma: f32,
        seed: u64,
    },
}

impl ImplicitFeatureMap {
    pub fn from_json(raw: &str) -> Result<Self> {
        Ok(serde_json::from_str(raw)?)
    }
}

// ============================================================================
// COLUMNAR FEATURE TABLES (`NodeFeatureTable` & `EdgeFeatureTable`)
// ============================================================================

mod sparse;

/// Multi-modal columnar node feature store backing [`EdgeKernelSpec`] and [`PropagateSpec`].
///
/// Holds typed `f32` numeric columns, exact 64-bit `i64` integer/timestamp/dictionary-string columns,
/// optional dense embeddings (both raw unnormalized and L2-normalized), and optional sparse feature sets.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NodeFeatureTable {
    pub num_nodes: usize,
    #[serde(default)]
    pub node_names: Option<Vec<String>>,
    #[serde(default)]
    pub f32_cols: Vec<(String, Vec<f32>)>,
    #[serde(default)]
    pub i64_cols: Vec<(String, Vec<i64>)>,
    #[serde(default)]
    pub raw_vectors: Option<(usize, Vec<f32>)>,
    #[serde(skip)]
    pub norm_vectors: Option<Arc<DenseVectorSet>>,
    /// One owner across local rules, JSON and Flight. Only the incidence columns are sent.
    #[serde(default, rename = "raw_sparse", with = "sparse")]
    pub sparse_features: Option<Arc<BipartiteFeatureSet>>,
}

impl NodeFeatureTable {
    pub fn new(num_nodes: usize) -> Self {
        Self {
            num_nodes,
            ..Self::default()
        }
    }

    pub fn from_json(raw: &str) -> Result<Self> {
        let mut nt: Self = serde_json::from_str(raw)?;
        nt.ensure_derived_caches()?;
        Ok(nt)
    }

    /// Project a compact subset of rows (`allowed` 0-based vertex IDs) when executing masked operators.
    pub fn select_rows(&self, allowed: &[u32]) -> Result<Self> {
        self.validate_columns()?;
        if allowed.iter().any(|&u| u as usize >= self.num_nodes) {
            return Err(Error::InvalidArgument("node outside feature table".into()));
        }
        let n = allowed.len();
        let mut result = Self::new(n);
        result.node_names = self
            .node_names
            .as_ref()
            .map(|names| allowed.iter().map(|&u| names[u as usize].clone()).collect());
        result.f32_cols = self
            .f32_cols
            .iter()
            .map(|(name, col)| {
                (
                    name.clone(),
                    allowed.iter().map(|&u| col[u as usize]).collect(),
                )
            })
            .collect();
        result.i64_cols = self
            .i64_cols
            .iter()
            .map(|(name, col)| {
                (
                    name.clone(),
                    allowed.iter().map(|&u| col[u as usize]).collect(),
                )
            })
            .collect();
        if let Some((dim, values)) = self.raw_vectors.as_ref() {
            let size = n
                .checked_mul(*dim)
                .ok_or_else(|| Error::InvalidArgument("vector selection overflow".into()))?;
            let mut flat = Vec::with_capacity(size);
            for &u in allowed {
                let start = u as usize * dim;
                flat.extend_from_slice(&values[start..start + dim]);
            }
            result.raw_vectors = Some((*dim, flat));
        }
        if let Some(s) = self.sparse_features.as_ref() {
            let (ptr, features, idf) = (&s.indptr, &s.indices, &s.idf_weights);
            let mut indptr = Vec::with_capacity(n + 1);
            let mut indices = Vec::new();
            indptr.push(0);
            for &u in allowed {
                let i = u as usize;
                let range = ptr[i] as usize..ptr[i + 1] as usize;
                indices.extend_from_slice(features.get(range).ok_or_else(|| {
                    Error::InvalidArgument("invalid sparse feature range".into())
                })?);
                indptr.push(indices.len() as i64);
            }
            // A node mask changes the row count, not the entity dictionary.
            result.sparse_features = Some(Arc::new(BipartiteFeatureSet::new(
                n,
                idf.len(),
                indptr,
                indices,
                idf.clone(),
                None,
                None,
            )?));
        }
        Ok(result)
    }

    pub fn with_node_names(mut self, names: Vec<String>) -> Result<Self> {
        if names.len() != self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "node_names length {} != num_nodes {}",
                names.len(),
                self.num_nodes
            )));
        }
        self.node_names = Some(names);
        Ok(self)
    }

    pub fn with_f32_col(mut self, name: impl Into<String>, values: Vec<f32>) -> Result<Self> {
        let name = name.into();
        if values.len() != self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "f32 column '{}' length {} != num_nodes {}",
                name,
                values.len(),
                self.num_nodes
            )));
        }
        if let Some(slot) = self.f32_cols.iter_mut().find(|(n, _)| n == &name) {
            slot.1 = values;
        } else {
            self.f32_cols.push((name, values));
        }
        Ok(self)
    }

    pub fn with_i64_col(mut self, name: impl Into<String>, values: Vec<i64>) -> Result<Self> {
        let name = name.into();
        if values.len() != self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "i64 column '{}' length {} != num_nodes {}",
                name,
                values.len(),
                self.num_nodes
            )));
        }
        if let Some(slot) = self.i64_cols.iter_mut().find(|(n, _)| n == &name) {
            slot.1 = values;
        } else {
            self.i64_cols.push((name, values));
        }
        Ok(self)
    }

    /// Add a categorical UTF-8 string column by dictionary-encoding distinct strings into exact `i64` IDs.
    pub fn with_str_col<S: AsRef<str>>(
        self,
        name: impl Into<String>,
        values: &[S],
    ) -> Result<Self> {
        let name = name.into();
        if values.len() != self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "string column '{}' length {} != num_nodes {}",
                name,
                values.len(),
                self.num_nodes
            )));
        }
        let mut dict: AHashMap<&str, i64> = AHashMap::new();
        let mut next_id = 1_i64;
        let mut ids = Vec::with_capacity(values.len());
        for s in values {
            let key = s.as_ref();
            let id = *dict.entry(key).or_insert_with(|| {
                let cur = next_id;
                next_id += 1;
                cur
            });
            ids.push(id);
        }
        self.with_i64_col(name, ids)
    }

    /// Attach raw unnormalized `num_nodes x dim` embeddings (also builds L2-normalized cache for `SimCosine`).
    pub fn with_raw_vectors(mut self, dim: usize, flat_data: Vec<f32>) -> Result<Self> {
        if dim == 0 || flat_data.len() != self.num_nodes * dim {
            return Err(Error::InvalidArgument(format!(
                "raw_vectors length {} must equal num_nodes ({}) * dim ({})",
                flat_data.len(),
                self.num_nodes,
                dim
            )));
        }
        let norm_ds = DenseVectorSet::from_flat_f32(&flat_data, dim, None)?;
        self.raw_vectors = Some((dim, flat_data));
        self.norm_vectors = Some(Arc::new(norm_ds));
        Ok(self)
    }

    /// Attach an existing L2-normalized [`DenseVectorSet`].
    pub fn with_dense_vector_set(mut self, vecs: Arc<DenseVectorSet>) -> Result<Self> {
        if vecs.num_nodes != self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "VectorSet num_nodes {} != NodeFeatureTable num_nodes {}",
                vecs.num_nodes, self.num_nodes
            )));
        }
        if self.raw_vectors.is_none() {
            self.raw_vectors = Some((vecs.dim, vecs.normalized_data.clone()));
        }
        self.norm_vectors = Some(vecs);
        Ok(self)
    }

    /// Attach an existing sparse [`BipartiteFeatureSet`].
    pub fn with_sparse_feature_set(mut self, feats: Arc<BipartiteFeatureSet>) -> Result<Self> {
        if feats.num_nodes != self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "FeatureSet num_nodes {} != NodeFeatureTable num_nodes {}",
                feats.num_nodes, self.num_nodes
            )));
        }
        self.sparse_features = Some(feats);
        Ok(self)
    }

    /// Validate the table and prepare normalized vectors after decoding.
    pub fn ensure_derived_caches(&mut self) -> Result<()> {
        if self.norm_vectors.is_none()
            && let Some((dim, ref raw)) = self.raw_vectors
            && self.num_nodes > 0
        {
            self.norm_vectors = Some(Arc::new(DenseVectorSet::from_flat_f32(raw, dim, None)?));
        }
        self.validate_columns()
    }

    /// Convert one or more Arrow [`RecordBatch`]es into a [`NodeFeatureTable`].
    pub fn from_arrow_batches(
        batches: &[RecordBatch],
        node_name_col: Option<&str>,
    ) -> Result<Self> {
        if batches.is_empty() {
            return Ok(Self::new(0));
        }
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        let schema = batches[0].schema();
        let mut table = Self::new(total_rows);
        let mut string_dicts: HashMap<String, (AHashMap<String, i64>, i64)> = HashMap::new();

        for (col_idx, field) in schema.fields().iter().enumerate() {
            let col_name = field.name().as_str();
            if Some(col_name) == node_name_col {
                let mut names = Vec::with_capacity(total_rows);
                for b in batches {
                    let arr = b.column(col_idx);
                    extract_string_column(arr.as_ref(), &mut names)?;
                }
                table = table.with_node_names(names)?;
                continue;
            }

            match field.data_type() {
                DataType::Float32 | DataType::Float64 => {
                    let mut vals = Vec::with_capacity(total_rows);
                    for b in batches {
                        extract_f32_column(b.column(col_idx).as_ref(), &mut vals)?;
                    }
                    table = table.with_f32_col(col_name, vals)?;
                }
                DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Boolean
                | DataType::Timestamp(_, _) => {
                    let mut vals = Vec::with_capacity(total_rows);
                    for b in batches {
                        extract_i64_column(
                            b.column(col_idx).as_ref(),
                            field.data_type(),
                            &mut vals,
                        )?;
                    }
                    table = table.with_i64_col(col_name, vals)?;
                }
                DataType::Utf8 | DataType::LargeUtf8 => {
                    let entry = string_dicts
                        .entry(col_name.to_string())
                        .or_insert_with(|| (AHashMap::new(), 1));
                    let mut ids = Vec::with_capacity(total_rows);
                    for b in batches {
                        let mut strs = Vec::with_capacity(b.num_rows());
                        extract_string_column(b.column(col_idx).as_ref(), &mut strs)?;
                        for s in strs {
                            let id = *entry.0.entry(s).or_insert_with(|| {
                                let c = entry.1;
                                entry.1 += 1;
                                c
                            });
                            ids.push(id);
                        }
                    }
                    table = table.with_i64_col(col_name, ids)?;
                }
                other => {
                    return Err(Error::InvalidArgument(format!(
                        "unsupported Arrow column '{}' type {:?} in NodeFeatureTable",
                        col_name, other
                    )));
                }
            }
        }
        Ok(table)
    }

    pub fn find_f32_col(&self, name: &str) -> Option<(usize, &[f32])> {
        self.f32_cols
            .iter()
            .enumerate()
            .find(|(_, (n, _))| n == name)
            .map(|(i, (_, v))| (i, v.as_slice()))
    }

    pub fn find_i64_col(&self, name: &str) -> Option<(usize, &[i64])> {
        self.i64_cols
            .iter()
            .enumerate()
            .find(|(_, (n, _))| n == name)
            .map(|(i, (_, v))| (i, v.as_slice()))
    }
}

/// Columnar edge attribute view extracted from `CsrGraph::edge_properties` and `CsrGraph::timestamps`.
#[derive(Debug, Clone, Default)]
pub struct EdgeFeatureTable {
    pub num_edges: usize,
    pub timestamps_ms: Option<Vec<i64>>,
    pub f32_cols: Vec<(String, Vec<f32>)>,
}

impl EdgeFeatureTable {
    pub fn from_arrow_and_timestamps(
        num_edges: usize,
        timestamps_ms: Option<&[i64]>,
        batch: Option<&RecordBatch>,
    ) -> Result<Self> {
        Self::project(num_edges, timestamps_ms, batch, None)
    }

    pub fn project(
        num_edges: usize,
        timestamps_ms: Option<&[i64]>,
        batch: Option<&RecordBatch>,
        columns: Option<&std::collections::BTreeSet<&str>>,
    ) -> Result<Self> {
        if batch.is_some_and(|b| b.num_rows() != num_edges)
            || timestamps_ms.is_some_and(|ts| ts.len() != num_edges)
        {
            return Err(Error::InvalidArgument(
                "edge attribute length mismatch".into(),
            ));
        }
        let mut f32_cols = Vec::new();
        if let Some(rb) = batch {
            for (idx, field) in rb.schema().fields().iter().enumerate() {
                if columns.is_some_and(|set| !set.contains(field.name().as_str())) {
                    continue;
                }
                if f32_cols.len() > u16::MAX as usize {
                    return Err(Error::InvalidArgument("too many edge columns".into()));
                }
                let col = rb.column(idx).as_ref();
                match field.data_type() {
                    DataType::Float32 | DataType::Float64 => {
                        let mut v = Vec::with_capacity(rb.num_rows());
                        extract_f32_column(col, &mut v)?;
                        f32_cols.push((field.name().clone(), v));
                    }
                    DataType::Int8
                    | DataType::Int16
                    | DataType::Int32
                    | DataType::Int64
                    | DataType::UInt8
                    | DataType::UInt16
                    | DataType::UInt32
                    | DataType::UInt64
                    | DataType::Boolean
                    | DataType::Timestamp(_, _) => {
                        let mut iv = Vec::with_capacity(rb.num_rows());
                        extract_i64_column(col, field.data_type(), &mut iv)?;
                        f32_cols.push((
                            field.name().clone(),
                            iv.into_iter().map(|x| x as f32).collect(),
                        ));
                    }
                    _ => {}
                }
            }
        }
        Ok(Self {
            num_edges,
            timestamps_ms: timestamps_ms.map(<[i64]>::to_vec),
            f32_cols,
        })
    }

    pub fn find_f32_col(&self, name: &str) -> Option<(usize, &[f32])> {
        self.f32_cols
            .iter()
            .enumerate()
            .find(|(_, (n, _))| n == name)
            .map(|(i, (_, v))| (i, v.as_slice()))
    }
}

fn extract_f32_column(arr: &dyn Array, out: &mut Vec<f32>) -> Result<()> {
    if let Some(a) = arr.as_any().downcast_ref::<Float32Array>() {
        for i in 0..a.len() {
            out.push(if a.is_null(i) { 0.0 } else { a.value(i) });
        }
        return Ok(());
    }
    if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() {
        for i in 0..a.len() {
            out.push(if a.is_null(i) { 0.0 } else { a.value(i) as f32 });
        }
        return Ok(());
    }
    Err(Error::InvalidArgument(
        "expected Float32 or Float64 Arrow array".into(),
    ))
}

fn extract_i64_column(arr: &dyn Array, dt: &DataType, out: &mut Vec<i64>) -> Result<()> {
    macro_rules! push_int {
        ($ty:ty) => {
            if let Some(a) = arr.as_any().downcast_ref::<$ty>() {
                for i in 0..a.len() {
                    out.push(if a.is_null(i) { 0 } else { a.value(i) as i64 });
                }
                return Ok(());
            }
        };
    }
    push_int!(Int64Array);
    push_int!(Int32Array);
    push_int!(Int16Array);
    push_int!(Int8Array);
    push_int!(UInt64Array);
    push_int!(UInt32Array);
    push_int!(UInt16Array);
    push_int!(UInt8Array);
    if let Some(a) = arr.as_any().downcast_ref::<BooleanArray>() {
        for i in 0..a.len() {
            out.push(if !a.is_null(i) && a.value(i) { 1 } else { 0 });
        }
        return Ok(());
    }
    if let DataType::Timestamp(unit, _) = dt {
        match unit {
            TimeUnit::Second => {
                if let Some(a) = arr.as_any().downcast_ref::<TimestampSecondArray>() {
                    for i in 0..a.len() {
                        out.push(if a.is_null(i) { 0 } else { a.value(i) * 1_000 });
                    }
                    return Ok(());
                }
            }
            TimeUnit::Millisecond => {
                if let Some(a) = arr.as_any().downcast_ref::<TimestampMillisecondArray>() {
                    for i in 0..a.len() {
                        out.push(if a.is_null(i) { 0 } else { a.value(i) });
                    }
                    return Ok(());
                }
            }
            TimeUnit::Microsecond => {
                if let Some(a) = arr.as_any().downcast_ref::<TimestampMicrosecondArray>() {
                    for i in 0..a.len() {
                        out.push(if a.is_null(i) { 0 } else { a.value(i) / 1_000 });
                    }
                    return Ok(());
                }
            }
            TimeUnit::Nanosecond => {
                if let Some(a) = arr.as_any().downcast_ref::<TimestampNanosecondArray>() {
                    for i in 0..a.len() {
                        out.push(if a.is_null(i) {
                            0
                        } else {
                            a.value(i) / 1_000_000
                        });
                    }
                    return Ok(());
                }
            }
        }
    }
    Err(Error::InvalidArgument(format!(
        "unsupported integer/timestamp Arrow column {:?}",
        dt
    )))
}

fn extract_string_column(arr: &dyn Array, out: &mut Vec<String>) -> Result<()> {
    if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
        for i in 0..a.len() {
            out.push(if a.is_null(i) {
                String::new()
            } else {
                a.value(i).to_string()
            });
        }
        return Ok(());
    }
    if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
        for i in 0..a.len() {
            out.push(if a.is_null(i) {
                String::new()
            } else {
                a.value(i).to_string()
            });
        }
        return Ok(());
    }
    Err(Error::InvalidArgument(
        "expected Utf8 or LargeUtf8 Arrow array".into(),
    ))
}

// ============================================================================
// FLAT BYTECODE COMPILER & ZERO-ALLOCATION STACK VM
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum I64Operand {
    NodeCol { side: NodeSide, idx: u16 },
    EdgeTs,
}

#[derive(Debug, Clone, Copy)]
enum VmInstr {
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
    instrs: Vec<VmInstr>,
    uses_sparse_features: bool,
    uses_dense_vectors: bool,
}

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
        crate::rules::check_expression(expr)?;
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

// ============================================================================
// RUNTIME WGSL SHADER EXPRESSION TRANSPILER (ZERO `wgpu` DEPENDENCY IN `tg-backend`)
// ============================================================================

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

/// Flattened GPU column layout packing all `f32` node columns, optional `[out_deg, in_deg, out_wsum]` stats,
/// and optional raw embeddings into one `f32` buffer, plus all `i64` node columns and optional edge timestamps
/// into one `(lo32, biased_hi32)` `u32` buffer so WebGPU stays strictly `<= 8` storage buffers!
pub struct PackedGpuNodeColumns {
    pub num_nodes: usize,
    pub num_f32_cols: usize,
    pub num_i64_cols: usize,
    pub deg_offset: u32,
    pub vec_offset: u32,
    pub vec_dim: u32,
    pub edge_ts_offset: u32,
    /// Column-major `[col_idx * num_nodes + vid]`, followed by `deg_stats` (`3 * num_nodes`) and `raw_vecs` (`num_nodes * vec_dim`).
    pub flat_f32: Vec<f32>,
    /// Column-major `[2 * (col_idx * num_nodes + vid)] = lo32`, `[+1] = biased_hi32` (`(val as u64) ^ (1u64 << 63)`),
    /// followed by optional edge timestamps at `edge_ts_offset`.
    pub flat_i64_u32x2: Vec<u32>,
}

impl PackedGpuNodeColumns {
    /// Node values, resident timestamps and streamed timestamps use the
    /// same word order and sign bias for exact signed integer comparisons.
    pub fn append_i64(words: &mut Vec<u32>, values: &[i64]) {
        for &value in values {
            let biased = (value as u64) ^ (1u64 << 63);
            words.extend_from_slice(&[biased as u32, (biased >> 32) as u32]);
        }
    }

    pub fn pack(
        nodes: Option<&NodeFeatureTable>,
        num_nodes: usize,
        deg_stats: Option<(&[u32], &[u32], &[f32])>,
        edge_timestamps_ms: Option<&[i64]>,
    ) -> Self {
        let nf = nodes.map_or(0, |nt| nt.f32_cols.len());
        let ni = nodes.map_or(0, |nt| nt.i64_cols.len());
        let (vec_dim, raw_slice): (usize, &[f32]) = nodes
            .and_then(|nt| {
                if let Some((d, ref raw)) = nt.raw_vectors {
                    Some((d, raw.as_slice()))
                } else if let Some(ref nv) = nt.norm_vectors {
                    Some((nv.dim, nv.normalized_data.as_slice()))
                } else {
                    None
                }
            })
            .unwrap_or((0, &[]));

        let deg_len = if deg_stats.is_some() {
            3 * num_nodes
        } else {
            0
        };
        let mut flat_f32 =
            Vec::with_capacity((nf * num_nodes + deg_len + num_nodes * vec_dim).max(1));
        if let Some(nt) = nodes {
            for (_, col) in &nt.f32_cols {
                flat_f32.extend_from_slice(&col[..num_nodes]);
            }
        }
        let deg_offset = flat_f32.len() as u32;
        if let Some((out_d, in_d, out_ws)) = deg_stats {
            for v in 0..num_nodes {
                // Keep the shader's three-word stride when a validated
                // propagation rule needs only a subset of these columns.
                flat_f32.push(out_d.get(v).copied().unwrap_or(0) as f32);
                flat_f32.push(in_d.get(v).copied().unwrap_or(0) as f32);
                flat_f32.push(out_ws.get(v).copied().unwrap_or(0.));
            }
        }
        let vec_offset = flat_f32.len() as u32;
        if vec_dim > 0 && raw_slice.len() >= num_nodes * vec_dim {
            flat_f32.extend_from_slice(&raw_slice[..(num_nodes * vec_dim)]);
        }
        if flat_f32.is_empty() {
            flat_f32.push(0.0);
        }

        let ts_len = edge_timestamps_ms.map_or(0, |t| t.len() * 2);
        let mut flat_i64_u32x2 = Vec::with_capacity((ni * num_nodes * 2 + ts_len).max(2));
        if let Some(nt) = nodes {
            for (_, col) in &nt.i64_cols {
                Self::append_i64(&mut flat_i64_u32x2, &col[..num_nodes]);
            }
        }
        let edge_ts_offset = flat_i64_u32x2.len() as u32;
        if let Some(ts_slice) = edge_timestamps_ms {
            Self::append_i64(&mut flat_i64_u32x2, ts_slice);
        }
        if flat_i64_u32x2.is_empty() {
            flat_i64_u32x2.extend_from_slice(&[0, 0]);
        }

        Self {
            num_nodes,
            num_f32_cols: nf,
            num_i64_cols: ni,
            deg_offset,
            vec_offset,
            vec_dim: vec_dim as u32,
            edge_ts_offset,
            flat_f32,
            flat_i64_u32x2,
        }
    }
}

/// Shared WGSL helper preamble supporting exact 64-bit biased `(lo, hi)` integer comparisons & subtraction,
/// Haversine distance, and numerically safe math intrinsics.
pub const WGSL_KERNEL_PREAMBLE: &str = r#"
fn tg_safe_div(a: f32, b: f32) -> f32 {
    if (abs(b) > 1e-30) { return a / b; }
    return 0.0;
}

fn tg_safe_mod(a: f32, b: f32) -> f32 {
    if (abs(b) > 1e-30) { return a - b * trunc(a / b); }
    return 0.0;
}

fn tg_safe_ln(x: f32) -> f32 {
    if (x > 0.0) { return log(x); }
    return -3.402823e38;
}

fn tg_i64_cmp(op: u32, a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> f32 {
    var r: bool = false;
    if (op == 0u) { r = (a_hi == b_hi) && (a_lo == b_lo); }
    else if (op == 1u) { r = (a_hi != b_hi) || (a_lo != b_lo); }
    else if (op == 2u) { r = (a_hi < b_hi) || ((a_hi == b_hi) && (a_lo < b_lo)); }
    else if (op == 3u) { r = (a_hi < b_hi) || ((a_hi == b_hi) && (a_lo <= b_lo)); }
    else if (op == 4u) { r = (a_hi > b_hi) || ((a_hi == b_hi) && (a_lo > b_lo)); }
    else { r = (a_hi > b_hi) || ((a_hi == b_hi) && (a_lo >= b_lo)); }
    return select(0.0, 1.0, r);
}

fn tg_i64_sub_f32(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> f32 {
    if ((a_hi > b_hi) || ((a_hi == b_hi) && (a_lo >= b_lo))) {
        let borrow: u32 = select(0u, 1u, a_lo < b_lo);
        let lo_diff: u32 = a_lo - b_lo;
        let hi_diff: u32 = (a_hi - b_hi) - borrow;
        return f32(hi_diff) * 4294967296.0 + f32(lo_diff);
    } else {
        let borrow: u32 = select(0u, 1u, b_lo < a_lo);
        let lo_diff: u32 = b_lo - a_lo;
        let hi_diff: u32 = (b_hi - a_hi) - borrow;
        return -(f32(hi_diff) * 4294967296.0 + f32(lo_diff));
    }
}

fn tg_i64_to_f32(lo: u32, hi: u32) -> f32 {
    let raw_hi = hi ^ 0x80000000u;
    if ((raw_hi & 0x80000000u) != 0u) {
        // Take the magnitude before rounding. For -1 the separate signed
        // high word and low word would round to -2^32 and +2^32.
        let low = (~lo) + 1u;
        let high = (~raw_hi) + select(0u, 1u, low == 0u);
        return -(f32(high) * 4294967296.0 + f32(low));
    }
    return f32(raw_hi) * 4294967296.0 + f32(lo);
}

fn tg_haversine_km(lat1_d: f32, lon1_d: f32, lat2_d: f32, lon2_d: f32) -> f32 {
    let rad = 0.01745329252;
    let dlat = (lat2_d - lat1_d) * rad;
    let dlon = (lon2_d - lon1_d) * rad;
    let s1 = sin(0.5 * dlat);
    let s2 = sin(0.5 * dlon);
    let a = clamp(s1 * s1 + cos(lat1_d * rad) * cos(lat2_d * rad) * s2 * s2, 0.0, 1.0);
    return 12742.0176 * asin(sqrt(a));
}
"#;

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
