//! Declarative edge-construction (`EdgeKernelSpec`), message-passing (`PropagateSpec`), and feature-map specs.

use super::columns::NodeFeatureTable;
use super::ir::KernelExpr;
use serde::{Deserialize, Serialize};
use tg_core::{Error, Result};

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
