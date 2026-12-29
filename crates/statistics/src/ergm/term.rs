use serde::{Deserialize, Serialize};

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
        if arg_opt.is_some()
            && !matches!(
                head.as_str(),
                "gwdegree" | "gwd" | "gwesp" | "nodematch" | "node_match"
            )
        {
            return Err(format!("ERGM term '{head}' does not accept an argument"));
        }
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
#[serde(tag = "term", rename_all = "snake_case", deny_unknown_fields)]
enum ErgmTermTagged {
    Edges {},
    #[serde(alias = "reciprocity")]
    Mutual {},
    #[serde(alias = "twostar", alias = "kstar2")]
    TwoStar {},
    #[serde(alias = "ostar2", alias = "outstar2")]
    OutStar2 {},
    #[serde(alias = "istar2", alias = "instar2")]
    InStar2 {},
    #[serde(alias = "twopath", alias = "m2star")]
    TwoPath {},
    #[serde(alias = "triangle", alias = "ttriad", alias = "transitive")]
    Triangles {},
    #[serde(alias = "ctriad", alias = "cyclictriads")]
    CyclicTriads {},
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
                ErgmTermTagged::Edges {} => Self::Edges,
                ErgmTermTagged::Mutual {} => Self::Mutual,
                ErgmTermTagged::TwoStar {} => Self::TwoStar,
                ErgmTermTagged::OutStar2 {} => Self::OutStar2,
                ErgmTermTagged::InStar2 {} => Self::InStar2,
                ErgmTermTagged::TwoPath {} => Self::TwoPath,
                ErgmTermTagged::Triangles {} => Self::Triangles,
                ErgmTermTagged::CyclicTriads {} => Self::CyclicTriads,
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
