//! Shared algorithm result structs, enumerations, and deterministic label compaction helpers.

use ahash::AHashMap;
use serde::{Deserialize, Serialize};
use tg_core::Result;

/// Sentinel distance returned by [`AnalyticsPlugin::bfs`] for vertices unreachable from `source`.
pub const UNREACHABLE_HOP: u32 = u32::MAX;

/// Optional callback hook allowing distributed runtimes to `AllReduce` the compact `entity_scores`
/// vector across cluster nodes each iteration.
pub type EntityAllReduceHook<'a> = &'a mut dyn FnMut(&mut [f32]) -> Result<()>;

/// Similarity join precision mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SimilarityMode {
    /// Lossless exact weighted/unweighted Jaccard via PPJoin rarity prefix filtering (`CPU` / `GPU` / `Distributed`).
    Exact,
    /// High-throughput approximate Jaccard via 64-byte DOPH 4-bit MinHash signatures (`CPU` / `GPU` / `Distributed`).
    ApproxDoph,
}

/// Numerical storage precision for dense embedding Cosine KNN (`build_cosine_knn`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VectorPrecision {
    /// Full IEEE-754 single precision (`f32` storage and `f32` dot-product accumulation).
    #[default]
    F32,
    /// Half-precision IEEE-754 binary16 storage (`2 x f16` packed per `u32` word, 2x lower VRAM/PCIe
    /// bandwidth) with `f32` mixed-precision dot-product accumulation.
    F16,
}

/// Convert an IEEE-754 `f32` to IEEE-754 binary16 (`f16`) bits using round-to-nearest-even (`RNE`).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        let payload = ((mant >> 13) as u16).max(1);
        return sign | 0x7C00 | payload;
    }

    let unbias = exp - 127 + 15;
    if unbias >= 31 {
        return sign | 0x7C00;
    }
    if unbias <= 0 {
        if unbias < -10 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - unbias) as u32;
        let half_bit = 1_u32 << (shift - 1);
        let mask = half_bit - 1;
        let mut h_mant = (full_mant >> shift) as u16;
        if (full_mant & half_bit) != 0 && ((full_mant & mask) != 0 || (h_mant & 1) != 0) {
            h_mant += 1;
        }
        return sign | h_mant;
    }

    let mut h_exp = (unbias as u16) << 10;
    let mut h_mant = (mant >> 13) as u16;
    let round_bits = mant & 0x1FFF;
    if round_bits > 0x1000 || (round_bits == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant >= 0x0400 {
            h_mant = 0;
            h_exp += 0x0400;
            if h_exp >= 0x7C00 {
                return sign | 0x7C00;
            }
        }
    }
    sign | h_exp | h_mant
}

/// Convert IEEE-754 binary16 (`f16`) bits back to exact IEEE-754 `f32` (matching WGSL `unpack2x16float`).
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127_i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

/// Pack a row-major `num_nodes x dim` `f32` slice into `num_nodes x ceil(dim / 2)` packed `f16x2` `u32` words
/// (trailing odd lane padded with `+0.0`).
pub fn pack_f16x2_rows(data: &[f32], num_nodes: usize, dim: usize) -> Vec<u32> {
    let words_per_row = dim.div_ceil(2);
    let mut packed = Vec::with_capacity(num_nodes * words_per_row);
    for r in 0..num_nodes {
        let row = &data[(r * dim)..((r + 1) * dim)];
        let mut c = 0_usize;
        while c + 1 < dim {
            let lo = f32_to_f16_bits(row[c]) as u32;
            let hi = f32_to_f16_bits(row[c + 1]) as u32;
            packed.push(lo | (hi << 16));
            c += 2;
        }
        if c < dim {
            let lo = f32_to_f16_bits(row[c]) as u32;
            packed.push(lo);
        }
    }
    packed
}

/// Stationary score vector output for iterative spectral / random-walk centralities.
#[derive(Debug, Clone)]
pub struct PageRankResult {
    /// Score per vertex (`length == num_nodes`).
    pub scores: Vec<f32>,
    /// Number of iterations executed.
    pub iterations: u32,
    /// Final $L_1$ or $L_2$ residual norm.
    pub residual_l1: f32,
}

/// Output of Kleinberg `HITS` Hub & Authority centrality.
#[derive(Debug, Clone)]
pub struct HitsResult {
    /// L2-normalized hub score per vertex (`length == num_nodes`).
    pub hubs: Vec<f32>,
    /// L2-normalized authority score per vertex (`length == num_nodes`).
    pub authorities: Vec<f32>,
    /// Number of iterations executed.
    pub iterations: u32,
    /// Final $L_1$ residual norm.
    pub residual_l1: f32,
}

/// Objective function for multi-level `leiden` community clustering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QualityObjective {
    /// Newman-Girvan weighted Modularity $Q(\gamma)$.
    Modularity,
    /// Traag Constant Potts Model (`CPM`), immune to the modularity resolution limit.
    Cpm,
}

/// Output of `leiden`, `louvain`, or `lpa` community detection.
#[derive(Debug, Clone)]
pub struct CommunityResult {
    /// Compact `0..num_communities` cluster assignment per vertex.
    pub labels: Vec<u32>,
    /// Number of distinct communities discovered.
    pub num_communities: usize,
    /// Final quality score (Modularity $Q$ or CPM objective).
    pub modularity: f64,
}

/// Output of Degree-Ordered DAG triangle counting and clustering coefficient computation.
#[derive(Debug, Clone)]
pub struct TriangleResult {
    /// Total number of distinct undirected triangles in the graph.
    pub total_triangles: u64,
    /// Number of undirected triangles incident to each vertex (`length == num_nodes`).
    pub per_node_triangles: Vec<u64>,
    /// Local clustering coefficient $C_u \in [0.0, 1.0]$ per vertex (`length == num_nodes`).
    pub local_clustering: Vec<f32>,
    /// Mean local clustering coefficient $\frac{1}{N} \sum_u C_u$.
    pub average_clustering: f64,
    /// Global transitivity $\frac{3 \times \text{total\_triangles}}{\sum_u \binom{d_u}{2}}$.
    pub transitivity: f64,
}

/// Output of projection-free bipartite Personalized PageRank (`implicit_ppr`).
#[derive(Debug, Clone)]
pub struct ImplicitPprResult {
    /// Stationary relevance scores for all left-side nodes (`length == num_nodes`).
    pub node_scores: Vec<f32>,
    /// Stationary relevance scores for all right-side features (`length == num_entities`).
    pub entity_scores: Vec<f32>,
    /// Number of power iterations executed until convergence.
    pub iterations: u32,
    /// Final $L_1$ residual norm between consecutive node score vectors.
    pub residual_l1: f32,
}

/// Output of single-source negative-weight shortest paths (`bellman_ford`).
#[derive(Debug, Clone, PartialEq)]
pub struct BellmanFordResult {
    /// True if a negative-weight cycle is reachable from `source` (distances/predecessors are empty when `true`).
    pub has_negative_cycle: bool,
    /// Shortest distance from `source` to each vertex (`length == num_nodes`, `f32::INFINITY` if unreachable).
    pub distances: Vec<f32>,
    /// Predecessor vertex on the shortest-path tree (`u32::MAX` for `source` or unreachable).
    pub predecessors: Vec<u32>,
}

/// A simple (loopless) weighted path returned by `k_shortest_paths`.
#[derive(Debug, Clone, PartialEq)]
pub struct ShortestPath {
    /// Total sum of edge weights along `nodes`.
    pub distance: f32,
    /// Ordered vertex sequence `[source, ..., target]`.
    pub nodes: Vec<u32>,
}

/// Output of Dinic maximum `s-t` flow & minimum cut (`max_flow`).
#[derive(Debug, Clone, PartialEq)]
pub struct MaxFlowResult {
    /// Maximum `source -> sink` flow value accumulated in IEEE-754 `f64`.
    pub max_flow: f64,
    /// Boolean mask of vertices on the `source` side of the minimum `s-t` cut (`length == num_nodes`).
    pub source_partition: Vec<bool>,
}

/// Canonical undirected edge `(src < dst)` annotated with its maximum $k$-truss membership (`>= 2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrussEdge {
    /// Lower vertex ID (`src < dst`).
    pub src: u32,
    /// Higher vertex ID (`src < dst`).
    pub dst: u32,
    /// Maximum $k \ge 2$ such that `(src, dst)` belongs to a subgraph where every edge participates in $\ge k - 2$ triangles.
    pub trussness: u32,
}

/// Output of triangle-support edge peeling (`k_truss`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KTrussResult {
    /// Highest `trussness` across all edges (`0` when the graph contains no non-self edges).
    pub max_truss: u32,
    /// Sorted canonical undirected edges (`src < dst`) and their `trussness`.
    pub edges: Vec<TrussEdge>,
}

/// Output of Welsh-Powell degree-ordered greedy vertex coloring (`greedy_coloring`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColoringResult {
    /// Number of distinct colors used (`0` on an empty graph).
    pub num_colors: u32,
    /// Assigned 0-based color class per vertex (`length == num_nodes`).
    pub colors: Vec<u32>,
}

/// Neighborhood similarity score formula for pairwise [`AnalyticsPlugin::link_prediction`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LinkPredictionMetric {
    /// Number of shared neighbors $|N(u) \cap N(v)|$.
    CommonNeighbors,
    /// Jaccard coefficient $\frac{|N(u) \cap N(v)|}{|N(u) \cup N(v)|}$.
    Jaccard,
    /// Adamic-Adar index $\sum_{w \in N(u) \cap N(v)} \frac{1}{\ln |N(w)|}$.
    #[default]
    AdamicAdar,
    /// Resource Allocation index $\sum_{w \in N(u) \cap N(v)} \frac{1}{|N(w)|}$.
    ResourceAllocation,
}

impl LinkPredictionMetric {
    /// Parse a case-insensitive metric name (`"adamic_adar"`, `"jaccard"`, `"common_neighbors"`, `"resource_allocation"`).
    pub fn parse_str(raw: &str) -> tg_core::Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "adamic_adar" | "adamic-adar" | "aa" => Ok(Self::AdamicAdar),
            "jaccard" => Ok(Self::Jaccard),
            "common_neighbors" | "common-neighbors" | "cn" => Ok(Self::CommonNeighbors),
            "resource_allocation" | "resource-allocation" | "ra" => Ok(Self::ResourceAllocation),
            other => Err(tg_core::Error::InvalidArgument(format!(
                "unknown link_prediction metric '{}' (expected 'adamic_adar', 'jaccard', 'common_neighbors', or 'resource_allocation')",
                other
            ))),
        }
    }

    /// Canonical snake_case identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CommonNeighbors => "common_neighbors",
            Self::Jaccard => "jaccard",
            Self::AdamicAdar => "adamic_adar",
            Self::ResourceAllocation => "resource_allocation",
        }
    }
}

/// Output of Edmonds Blossom maximum-weight general-graph matching (`max_weight_matching`).
#[derive(Debug, Clone, PartialEq)]
pub struct MatchingResult {
    /// Exact sum of weights of all matched edges (`f64`).
    pub total_weight: f64,
    /// Canonical matched vertex pairs `(u, v, weight)` with `u < v`, sorted ascending by `u`.
    pub pairs: Vec<(u32, u32, f32)>,
}

/// Compact arbitrary vertex component/community IDs into contiguous `0..num_groups` in first-seen order.
pub fn compact_labels_inplace(labels: &mut [u32]) -> usize {
    let mut map = AHashMap::<u32, u32>::new();
    let mut next_id = 0_u32;
    for slot in labels.iter_mut() {
        let id = *map.entry(*slot).or_insert_with(|| {
            let assigned = next_id;
            next_id += 1;
            assigned
        });
        *slot = id;
    }
    next_id as usize
}

// ============================================================================
// EXPONENTIAL RANDOM GRAPH MODEL (ERGM) SPECIFICATION & RESULT TYPES
// ============================================================================

/// Estimation method for Exponential Random Graph Models (`ergm_fit`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErgmMethod {
    /// Automatically choose full exact dyad MPLE when total dyads $\le 500,000$, or Raftery
    /// offset-corrected Case-Control Sampled MPLE on larger graphs.
    #[default]
    Auto,
    /// Maximum Pseudolikelihood Estimation (`neg_sample_ratio == 0` evaluates all dyads;
    /// `neg_sample_ratio > 0` uses Raftery Case-Control negative sampling with exact log-odds offset).
    Mple,
    /// Multi-chain parallel Tie-No-Tie (`TNT`) Monte Carlo Maximum Likelihood Estimation (`MCMLE`)
    /// warm-started from MPLE with Hummel-Hunter-Handcock partial stepping.
    McmcMle,
}

impl ErgmMethod {
    /// Parse a case-insensitive ERGM method string (`"auto"`, `"mple"`, `"mcmc_mle"` / `"mcmle"`).
    pub fn parse_str(raw: &str) -> tg_core::Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "mple" | "pseudolikelihood" => Ok(Self::Mple),
            "mcmc_mle" | "mcmc-mle" | "mcmle" | "mcmc" => Ok(Self::McmcMle),
            other => Err(tg_core::Error::InvalidArgument(format!(
                "unknown ergm method '{}' (expected 'auto', 'mple', or 'mcmc_mle')",
                other
            ))),
        }
    }
}

/// Sufficient-statistic term $g_k(y)$ in an Exponential Random Graph Model
/// $P_\theta(Y = y) = \kappa(\theta)^{-1} \exp(\theta^\top g(y))$.
///
/// Deserializes from either tagged JSON objects (e.g. `{"term": "gwesp", "decay": 0.5}`)
/// or concise string shorthands (e.g. `"edges"`, `"mutual"`, `"gwesp:0.5"`, `"nodematch"`).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "term", rename_all = "snake_case")]
pub enum ErgmTerm {
    /// Baseline edge count $|E|$ ($\Delta_{ij} = 1$).
    Edges,
    /// Reciprocal dyads $\sum_{i < j} y_{ij} y_{ji}$ (directed graphs only; $\Delta_{i \to j} = y_{ji}$).
    Mutual,
    /// Undirected 2-stars $\sum_v \binom{d_v}{2}$ (undirected graphs only; $\Delta_{ij} = d^-_i + d^-_j$).
    TwoStar,
    /// Directed outgoing 2-stars $\sum_v \binom{d^{\text{out}}_v}{2}$ (directed graphs only).
    OutStar2,
    /// Directed incoming 2-stars $\sum_v \binom{d^{\text{in}}_v}{2}$ (directed graphs only).
    InStar2,
    /// Directed non-reciprocal 2-paths $u \to v \to w$ ($u \ne w$, directed graphs only).
    TwoPath,
    /// Undirected triangles $\sum_{i<j<k} y_{ij}y_{jk}y_{ik}$, or directed transitive triads (`ttriad`)
    /// $\sum_{u \ne v \ne w} y_{uv} y_{vw} y_{uw}$.
    Triangles,
    /// Directed cyclic 3-triads (`ctriad`) $\frac{1}{3} \sum_{u \ne v \ne w} y_{uv} y_{vw} y_{wu}$ (directed only).
    CyclicTriads,
    /// Curved anti-degeneracy Geometrically Weighted Degree (`decay >= 0.0`).
    Gwdegree {
        /// Geometric decay parameter $\alpha \ge 0.0$ (typical `0.25 .. 1.0`).
        decay: f64,
    },
    /// Curved anti-degeneracy Geometrically Weighted Edgewise Shared Partners (`decay >= 0.0`).
    /// Uses shared neighbors on undirected graphs and outgoing two-path (`OTP`) transitive partners on directed graphs.
    Gwesp {
        /// Geometric decay parameter $\alpha \ge 0.0$ (typical `0.25 .. 1.0`).
        decay: f64,
    },
    /// Discrete nodal homophily $\mathbf{1}[c_i = c_j]$. Uses `CsrGraph::node_types` when `values` is `None`.
    NodeMatch {
        /// Optional display label for the covariate in output tables.
        #[serde(default)]
        name: Option<String>,
        /// Optional discrete category per vertex (`length == num_nodes`); `None` uses `graph.node_types`.
        #[serde(default)]
        values: Option<Vec<u32>>,
    },
    /// Continuous nodal main effect $x_i + x_j$ (`values.len() == num_nodes`).
    NodeCov {
        /// Optional display label for the covariate.
        #[serde(default)]
        name: Option<String>,
        /// Continuous attribute value per vertex.
        values: Vec<f64>,
    },
    /// Directed sender covariate effect $x_i$ (`values.len() == num_nodes`, directed only).
    NodeOutCov {
        /// Optional display label for the covariate.
        #[serde(default)]
        name: Option<String>,
        /// Continuous attribute value per vertex.
        values: Vec<f64>,
    },
    /// Directed receiver covariate effect $x_j$ (`values.len() == num_nodes`, directed only).
    NodeInCov {
        /// Optional display label for the covariate.
        #[serde(default)]
        name: Option<String>,
        /// Continuous attribute value per vertex.
        values: Vec<f64>,
    },
    /// Absolute continuous covariate gap $|x_i - x_j|$ (`values.len() == num_nodes`).
    AbsDiff {
        /// Optional display label for the covariate.
        #[serde(default)]
        name: Option<String>,
        /// Continuous attribute value per vertex.
        values: Vec<f64>,
    },
}

impl ErgmTerm {
    /// Human-readable canonical term label for coefficient summary tables.
    pub fn label(&self) -> String {
        match self {
            Self::Edges => "edges".to_string(),
            Self::Mutual => "mutual".to_string(),
            Self::TwoStar => "two_star".to_string(),
            Self::OutStar2 => "ostar2".to_string(),
            Self::InStar2 => "istar2".to_string(),
            Self::TwoPath => "twopath".to_string(),
            Self::Triangles => "triangles".to_string(),
            Self::CyclicTriads => "ctriad".to_string(),
            Self::Gwdegree { decay } => format!("gwdegree({decay:.3})"),
            Self::Gwesp { decay } => format!("gwesp({decay:.3})"),
            Self::NodeMatch { name, .. } => match name {
                Some(n) if !n.is_empty() => format!("nodematch({n})"),
                _ => "nodematch".to_string(),
            },
            Self::NodeCov { name, .. } => match name {
                Some(n) if !n.is_empty() => format!("nodecov({n})"),
                _ => "nodecov".to_string(),
            },
            Self::NodeOutCov { name, .. } => match name {
                Some(n) if !n.is_empty() => format!("nodeocov({n})"),
                _ => "nodeocov".to_string(),
            },
            Self::NodeInCov { name, .. } => match name {
                Some(n) if !n.is_empty() => format!("nodeicov({n})"),
                _ => "nodeicov".to_string(),
            },
            Self::AbsDiff { name, .. } => match name {
                Some(n) if !n.is_empty() => format!("absdiff({n})"),
                _ => "absdiff".to_string(),
            },
        }
    }

    /// Parse a concise string shorthand such as `"edges"`, `"mutual"`, `"triangles"`,
    /// `"gwesp"` (default `decay = 0.5`), `"gwesp:0.6"`, `"gwdegree:0.4"`, or `"nodematch"`.
    pub fn parse_shorthand(raw: &str) -> std::result::Result<Self, String> {
        let trimmed = raw.trim();
        let (head, arg_opt) = match trimmed.split_once(':') {
            Some((h, a)) => (h.trim().to_ascii_lowercase(), Some(a.trim())),
            None => (trimmed.to_ascii_lowercase(), None),
        };
        let parse_decay = |arg: Option<&str>| -> std::result::Result<f64, String> {
            match arg {
                None | Some("") => Ok(0.5),
                Some(s) => s
                    .parse::<f64>()
                    .map_err(|_| format!("invalid decay float '{s}' in ERGM term '{trimmed}'")),
            }
        };
        match head.as_str() {
            "edges" | "edge" => Ok(Self::Edges),
            "mutual" | "reciprocity" => Ok(Self::Mutual),
            "two_star" | "twostar" | "kstar2" => Ok(Self::TwoStar),
            "ostar2" | "out_star2" | "outstar2" => Ok(Self::OutStar2),
            "istar2" | "in_star2" | "instar2" => Ok(Self::InStar2),
            "twopath" | "two_path" | "m2star" => Ok(Self::TwoPath),
            "triangles" | "triangle" | "ttriad" | "transitive" => Ok(Self::Triangles),
            "ctriad" | "cyclic_triads" | "cyclictriads" => Ok(Self::CyclicTriads),
            "gwdegree" | "gwd" => Ok(Self::Gwdegree {
                decay: parse_decay(arg_opt)?,
            }),
            "gwesp" => Ok(Self::Gwesp {
                decay: parse_decay(arg_opt)?,
            }),
            "nodematch" | "node_match" => Ok(Self::NodeMatch {
                name: arg_opt.filter(|s| !s.is_empty()).map(ToString::to_string),
                values: None,
            }),
            other => Err(format!(
                "unknown ERGM shorthand term '{other}' (expected edges, mutual, two_star, ostar2, istar2, twopath, triangles, ctriad, gwdegree[:decay], gwesp[:decay], or nodematch)"
            )),
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "term", rename_all = "snake_case")]
enum ErgmTermTagged {
    Edges,
    #[serde(alias = "reciprocity")]
    Mutual,
    #[serde(alias = "twostar", alias = "kstar2")]
    TwoStar,
    #[serde(alias = "ostar2", alias = "outstar2")]
    OutStar2,
    #[serde(alias = "istar2", alias = "instar2")]
    InStar2,
    #[serde(alias = "twopath", alias = "m2star")]
    TwoPath,
    #[serde(alias = "triangle", alias = "ttriad", alias = "transitive")]
    Triangles,
    #[serde(alias = "ctriad", alias = "cyclictriads")]
    CyclicTriads,
    #[serde(alias = "gwd")]
    Gwdegree {
        #[serde(default = "default_ergm_decay")]
        decay: f64,
    },
    Gwesp {
        #[serde(default = "default_ergm_decay")]
        decay: f64,
    },
    #[serde(alias = "nodematch")]
    NodeMatch {
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        values: Option<Vec<u32>>,
    },
    #[serde(alias = "nodecov")]
    NodeCov {
        #[serde(default)]
        name: Option<String>,
        values: Vec<f64>,
    },
    #[serde(alias = "nodeocov", alias = "nodeoutcov")]
    NodeOutCov {
        #[serde(default)]
        name: Option<String>,
        values: Vec<f64>,
    },
    #[serde(alias = "nodeicov", alias = "nodeincov")]
    NodeInCov {
        #[serde(default)]
        name: Option<String>,
        values: Vec<f64>,
    },
    #[serde(alias = "absdiff")]
    AbsDiff {
        #[serde(default)]
        name: Option<String>,
        values: Vec<f64>,
    },
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ErgmTermWire {
    Shorthand(String),
    Tagged(ErgmTermTagged),
}

fn default_ergm_decay() -> f64 {
    0.5
}

impl<'de> Deserialize<'de> for ErgmTerm {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        match ErgmTermWire::deserialize(deserializer)? {
            ErgmTermWire::Shorthand(s) => {
                Self::parse_shorthand(&s).map_err(serde::de::Error::custom)
            }
            ErgmTermWire::Tagged(t) => Ok(match t {
                ErgmTermTagged::Edges => Self::Edges,
                ErgmTermTagged::Mutual => Self::Mutual,
                ErgmTermTagged::TwoStar => Self::TwoStar,
                ErgmTermTagged::OutStar2 => Self::OutStar2,
                ErgmTermTagged::InStar2 => Self::InStar2,
                ErgmTermTagged::TwoPath => Self::TwoPath,
                ErgmTermTagged::Triangles => Self::Triangles,
                ErgmTermTagged::CyclicTriads => Self::CyclicTriads,
                ErgmTermTagged::Gwdegree { decay } => Self::Gwdegree { decay },
                ErgmTermTagged::Gwesp { decay } => Self::Gwesp { decay },
                ErgmTermTagged::NodeMatch { name, values } => Self::NodeMatch { name, values },
                ErgmTermTagged::NodeCov { name, values } => Self::NodeCov { name, values },
                ErgmTermTagged::NodeOutCov { name, values } => Self::NodeOutCov { name, values },
                ErgmTermTagged::NodeInCov { name, values } => Self::NodeInCov { name, values },
                ErgmTermTagged::AbsDiff { name, values } => Self::AbsDiff { name, values },
            }),
        }
    }
}

fn default_ergm_neg_ratio() -> usize {
    10
}
fn default_ergm_max_iters() -> u32 {
    50
}
fn default_ergm_tol() -> f64 {
    1e-7
}
fn default_ergm_mcmc_phases() -> u32 {
    6
}
fn default_ergm_burn_in() -> usize {
    20_000
}
fn default_ergm_samples() -> usize {
    2_048
}
fn default_ergm_interval() -> usize {
    64
}
fn default_ergm_chains() -> usize {
    8
}
fn default_ergm_seed() -> u64 {
    42
}

/// Configuration options for Exponential Random Graph Model parameter fitting (`ergm_fit`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErgmFitOpts {
    /// Ordered list of sufficient-statistic terms $g_1(y), \dots, g_p(y)$.
    pub terms: Vec<ErgmTerm>,
    /// Estimator selection (`Auto`, `Mple`, or `McmcMle`).
    #[serde(default)]
    pub method: ErgmMethod,
    /// Negative-to-positive dyad sampling ratio $m$ for Case-Control MPLE (`0` forces 100% dyad scan).
    #[serde(default = "default_ergm_neg_ratio")]
    pub neg_sample_ratio: usize,
    /// Optional vertex-cluster bootstrap replications (`0` uses analytical / sandwich covariance).
    #[serde(default)]
    pub bootstrap_reps: usize,
    /// Maximum damped Newton-Raphson / IRLS iterations (`>= 1`).
    #[serde(default = "default_ergm_max_iters")]
    pub max_iters: u32,
    /// Infinity-norm parameter update convergence tolerance (`> 0.0`).
    #[serde(default = "default_ergm_tol")]
    pub tol: f64,
    /// Optional $L_2$ ridge penalty (`>= 0.0`) stabilizing separated covariates.
    #[serde(default)]
    pub l2_penalty: f64,
    /// Number of outer Geyer-Thompson importance-sampling phases when `method == McmcMle`.
    #[serde(default = "default_ergm_mcmc_phases")]
    pub mcmc_phases: u32,
    /// Initial Tie-No-Tie (`TNT`) burn-in proposals per parallel chain in `McmcMle`.
    #[serde(default = "default_ergm_burn_in")]
    pub mcmc_burn_in: usize,
    /// Total MCMC draws collected across chains per phase in `McmcMle`.
    #[serde(default = "default_ergm_samples")]
    pub mcmc_samples: usize,
    /// Proposal thinning interval between consecutive MCMC draws.
    #[serde(default = "default_ergm_interval")]
    pub mcmc_interval: usize,
    /// Number of parallel Rayon TNT Markov chains in `McmcMle`.
    #[serde(default = "default_ergm_chains")]
    pub mcmc_chains: usize,
    /// Deterministic PRNG seed for Case-Control negative sampling, bootstrap, and MCMC chains.
    #[serde(default = "default_ergm_seed")]
    pub seed: u64,
}

impl ErgmFitOpts {
    /// Create default [`ErgmFitOpts`] (`method = Auto`, `neg_sample_ratio = 10`, `tol = 1e-7`) for `terms`.
    pub fn new(terms: Vec<ErgmTerm>) -> Self {
        Self {
            terms,
            method: ErgmMethod::Auto,
            neg_sample_ratio: default_ergm_neg_ratio(),
            bootstrap_reps: 0,
            max_iters: default_ergm_max_iters(),
            tol: default_ergm_tol(),
            l2_penalty: 0.0,
            mcmc_phases: default_ergm_mcmc_phases(),
            mcmc_burn_in: default_ergm_burn_in(),
            mcmc_samples: default_ergm_samples(),
            mcmc_interval: default_ergm_interval(),
            mcmc_chains: default_ergm_chains(),
            seed: default_ergm_seed(),
        }
    }
}

/// Fitted parameter, standard error, Wald test statistics, and MCMC convergence diagnostic for one [`ErgmTerm`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErgmTermEstimate {
    /// Canonical term name (e.g. `"edges"`, `"mutual"`, `"gwesp(0.500)"`).
    pub name: String,
    /// Fitted parameter $\hat{\theta}_k$.
    pub theta: f64,
    /// Estimated standard error $\text{SE}(\hat{\theta}_k)$.
    pub std_error: f64,
    /// Wald $Z$-statistic $\hat{\theta}_k / \text{SE}(\hat{\theta}_k)$.
    pub z_score: f64,
    /// Two-sided normal $p$-value `erfc(|z| / sqrt(2))`.
    pub p_value: f64,
    /// Exact sufficient statistic $g_k(y_{\text{obs}})$ measured on the observed graph.
    pub observed_stat: f64,
    /// Standardized MCMC simulation bias $(\bar{g}_k(\hat{\theta}) - g_k(y_{\text{obs}})) / \text{SD}(g_k)$
    /// (`Some` for `McmcMle`, `None` for `Mple`; `|t| < 0.15` indicates strong MCMC convergence).
    pub mcmc_t_ratio: Option<f64>,
    /// Pooled within-chain lag-1 sample autocorrelation $\rho_1 \in [-1, 1]$ across thinned MCMC draws
    /// (`Some` for `McmcMle`, `None` for `Mple`; `|\rho_1| < 0.4` indicates adequate thinning).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mcmc_lag1_autocorr: Option<f64>,
    /// Effective MCMC sample size $\text{ESS} \in [1, S]$ estimated from within-chain lag-1 autocorrelation
    /// (`Some` for `McmcMle`, `None` for `Mple`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mcmc_ess: Option<f64>,
}

/// Complete statistical output of [`AnalyticsPlugin::ergm_fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErgmFitResult {
    /// Concrete estimator executed: `"exact_mple"`, `"sampled_mple"`, or `"mcmc_mle"`.
    pub method_used: String,
    /// Always `true`: ERGM parameter inference optimizes either a composite pseudolikelihood
    /// (`exact_mple` / `sampled_mple`) or a Monte Carlo likelihood approximation (`mcmc_mle`).
    pub is_approximate: bool,
    /// Explicit human-readable note explaining the statistical approximation regime of `method_used`.
    pub precision_note: String,
    /// Per-term estimates in the exact order of `opts.terms`.
    pub estimates: Vec<ErgmTermEstimate>,
    /// Row-major $p \times p$ parameter covariance matrix.
    pub covariance: Vec<f64>,
    /// Log-pseudolikelihood (`MPLE`) or path-sampled bridge log-likelihood (`MCMLE`).
    pub log_likelihood: f64,
    /// Akaike Information Criterion ($-2 \ell + 2p$).
    pub aic: f64,
    /// Bayesian Information Criterion ($-2 \ell + p \ln D_{\text{total}}$).
    pub bic: f64,
    /// Number of vertices $N$ in the evaluated simple graph.
    pub num_nodes: usize,
    /// Number of unique non-self edges $|E|$ in the evaluated simple graph.
    pub num_edges: usize,
    /// Number of dyads evaluated (`N*(N-1)/2` or `N*(N-1)` for `exact_mple`, `|E| + M_neg` for `sampled_mple`).
    pub evaluated_dyads: u64,
    /// Number of IRLS Newton steps (`MPLE`) or outer Geyer-Thompson MCMC phases (`MCMLE`) executed.
    pub iterations: u32,
    /// True if parameter updates converged within `opts.tol`.
    pub converged: bool,
    /// True if MCMC simulation statistics drifted significantly from `observed_stat` (`max |t_ratio| > 0.35`).
    pub degeneracy_warning: bool,
}

/// Configuration options for Tie-No-Tie (`TNT`) Markov chain ERGM graph simulation (`ergm_simulate`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErgmSimulateOpts {
    /// Sufficient-statistic terms $g_1(y), \dots, g_p(y)$.
    pub terms: Vec<ErgmTerm>,
    /// Parameter vector $\theta \in \mathbb{R}^p$ (`theta.len() == terms.len()`).
    pub theta: Vec<f64>,
    /// Number of TNT Metropolis-Hastings proposals before emitting the simulated graph.
    #[serde(default = "default_ergm_burn_in")]
    pub burn_in: usize,
    /// Start the Markov chain from the observed graph's edges (`true`) or from an independent
    /// baseline density initialization (`false`).
    #[serde(default)]
    pub start_from_observed: bool,
    /// Deterministic PRNG seed.
    #[serde(default = "default_ergm_seed")]
    pub seed: u64,
}

impl ErgmSimulateOpts {
    /// Construct simulation options for `(terms, theta)` with `25_000` burn-in steps.
    pub fn new(terms: Vec<ErgmTerm>, theta: Vec<f64>) -> Self {
        Self {
            terms,
            theta,
            burn_in: 25_000,
            start_from_observed: false,
            seed: default_ergm_seed(),
        }
    }
}

fn default_ergm_gof_nsim() -> usize {
    100
}
fn default_ergm_gof_interval() -> usize {
    512
}
fn default_ergm_gof_max_deg_bin() -> usize {
    16
}
fn default_ergm_gof_max_esp_bin() -> usize {
    12
}
fn default_ergm_gof_max_dist_bin() -> usize {
    10
}
fn default_true_flag() -> bool {
    true
}

/// Configuration options for ERGM Goodness-of-Fit diagnostics (`ergm_gof`, Hunter-Goodreau-Handcock 2008).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErgmGofOpts {
    /// Sufficient-statistic terms $g_1(y), \dots, g_p(y)$.
    pub terms: Vec<ErgmTerm>,
    /// Fitted parameter vector $\hat{\theta} \in \mathbb{R}^p$ (`theta.len() == terms.len()`).
    pub theta: Vec<f64>,
    /// Number of synthetic networks simulated across parallel TNT Markov chains (`>= 2`).
    #[serde(default = "default_ergm_gof_nsim")]
    pub nsim: usize,
    /// Initial TNT burn-in proposals per parallel chain before collecting GOF draws.
    #[serde(default = "default_ergm_burn_in")]
    pub burn_in: usize,
    /// Proposal thinning interval between consecutive GOF graph draws on each chain.
    #[serde(default = "default_ergm_gof_interval")]
    pub interval: usize,
    /// Number of parallel Rayon TNT Markov chains.
    #[serde(default = "default_ergm_chains")]
    pub mcmc_chains: usize,
    /// Tail cap bin for degree histograms (`0..max_degree_bin` plus `">={max_degree_bin}"`).
    #[serde(default = "default_ergm_gof_max_deg_bin")]
    pub max_degree_bin: usize,
    /// Tail cap bin for edgewise shared partners (`0..max_esp_bin` plus `">={max_esp_bin}"`).
    #[serde(default = "default_ergm_gof_max_esp_bin")]
    pub max_esp_bin: usize,
    /// Tail cap bin for geodesic shortest-path hop distances (`1..max_distance_bin`, `">={max_distance_bin}"`, `"unreachable"`).
    #[serde(default = "default_ergm_gof_max_dist_bin")]
    pub max_distance_bin: usize,
    /// Whether to evaluate geodesic shortest-path distance distribution (`"distance"`).
    #[serde(default = "default_true_flag")]
    pub include_distance: bool,
    /// Number of BFS source pivots per graph for `"distance"` (`0` runs exact all-sources BFS when
    /// `N <= 512` and `128` stratified pivots scaled unbiasedly to total dyads when `N > 512`).
    #[serde(default)]
    pub distance_pivots: usize,
    /// Start all chains from the observed graph (`true`) or mix observed and independent baseline density starts (`false`).
    #[serde(default)]
    pub start_from_observed: bool,
    /// Deterministic PRNG seed.
    #[serde(default = "default_ergm_seed")]
    pub seed: u64,
}

impl ErgmGofOpts {
    /// Construct default [`ErgmGofOpts`] (`nsim = 100`, `burn_in = 20_000`, `interval = 512`, `mcmc_chains = 8`).
    pub fn new(terms: Vec<ErgmTerm>, theta: Vec<f64>) -> Self {
        Self {
            terms,
            theta,
            nsim: default_ergm_gof_nsim(),
            burn_in: default_ergm_burn_in(),
            interval: default_ergm_gof_interval(),
            mcmc_chains: default_ergm_chains(),
            max_degree_bin: default_ergm_gof_max_deg_bin(),
            max_esp_bin: default_ergm_gof_max_esp_bin(),
            max_distance_bin: default_ergm_gof_max_dist_bin(),
            include_distance: true,
            distance_pivots: 0,
            start_from_observed: false,
            seed: default_ergm_seed(),
        }
    }
}

/// One Goodness-of-Fit diagnostic bin comparing observed network structure against `nsim` simulated ERGM draws.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErgmGofBin {
    /// Diagnostic family: `"model"`, `"degree"`, `"out_degree"`, `"in_degree"`, `"esp"`, or `"distance"`.
    pub category: String,
    /// Human-readable bin label (e.g. `"edges"`, `"deg=2"`, `"esp=1"`, `"dist=3"`, `"unreachable"`).
    pub label: String,
    /// Non-negative bin index within `category` (`u32::MAX` for `"unreachable"`).
    pub bin_index: u32,
    /// Observed count or statistic on the input graph.
    pub observed: f64,
    /// Mean across `nsim` simulated ERGM graphs.
    pub sim_mean: f64,
    /// Sample standard deviation across `nsim` simulated ERGM graphs.
    pub sim_sd: f64,
    /// Minimum across `nsim` simulated ERGM graphs.
    pub sim_min: f64,
    /// 2.5th percentile (lower bound of 95% Monte Carlo confidence envelope).
    pub sim_q025: f64,
    /// Median (50th percentile) across `nsim` simulated ERGM graphs.
    pub sim_median: f64,
    /// 97.5th percentile (upper bound of 95% Monte Carlo confidence envelope).
    pub sim_q975: f64,
    /// Maximum across `nsim` simulated ERGM graphs.
    pub sim_max: f64,
    /// Standardized simulation deviation `(sim_mean - observed) / sim_sd`.
    pub z_score: f64,
    /// Two-sided empirical Monte Carlo $p$-value `min(1.0, 2 * min(P(sim <= obs), P(sim >= obs)))`
    /// (`p_value >= 0.05` indicates no significant discrepancy between observed and simulated structure).
    pub p_value: f64,
}

/// Complete Goodness-of-Fit diagnostic report produced by [`AnalyticsPlugin::ergm_gof`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErgmGofResult {
    /// Number of simulated synthetic networks evaluated.
    pub nsim: usize,
    /// TNT burn-in proposals executed per chain.
    pub burn_in: usize,
    /// TNT thinning proposals executed between draws.
    pub interval: usize,
    /// Number of vertices $N$ in the evaluated simple graph.
    pub num_nodes: usize,
    /// Number of unique non-self edges $|E|$ in the observed graph.
    pub num_edges: usize,
    /// Whether the evaluated graph is directed.
    pub is_directed: bool,
    /// Always `true` (`OpPrecision::StatisticalEstimator`).
    pub is_approximate: bool,
    /// Human-readable description of the MCMC simulation & geodesic evaluation regime.
    pub precision_note: String,
    /// Worst `|z_score|` (`|t-ratio|`) across `"model"` sufficient statistics (`< 0.15` indicates strong MCMC centering).
    pub max_model_abs_t_ratio: f64,
    /// Minimum Monte Carlo `p_value` across auxiliary structural GOF bins (`degree` / `esp` / `distance`).
    pub min_p_value: f64,
    /// Fraction (`0.0..=1.0`) of auxiliary structural GOF bins with empirical `p_value >= 0.05`.
    pub pass_rate_05: f64,
    /// Ordered diagnostic bins across `"model"`, `"degree"` (or `"out_degree"` + `"in_degree"`), `"esp"`, and `"distance"`.
    pub bins: Vec<ErgmGofBin>,
}
