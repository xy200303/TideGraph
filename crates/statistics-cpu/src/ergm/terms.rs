use tg_core::{Error, Result};
use tg_statistics::ErgmTerm;

const POW_LUT_LEN: usize = 512;
pub(super) struct DecayLut {
    exp_decay: f64,
    base_q: f64, // 1 - exp(-decay)
    pows: Box<[f64; POW_LUT_LEN]>,
}

impl DecayLut {
    pub(super) fn new(decay: f64) -> Self {
        let exp_decay = decay.exp();
        let base_q = if decay == 0.0 {
            0.0
        } else {
            1.0 - (-decay).exp()
        };
        let mut pows = Box::new([0.0_f64; POW_LUT_LEN]);
        pows[0] = 1.0;
        for k in 1..POW_LUT_LEN {
            pows[k] = if base_q == 0.0 {
                0.0
            } else {
                pows[k - 1] * base_q
            };
        }
        Self {
            exp_decay,
            base_q,
            pows,
        }
    }

    #[inline]
    pub(super) fn pow(&self, k: usize) -> f64 {
        if k < POW_LUT_LEN {
            self.pows[k]
        } else if self.base_q == 0.0 {
            0.0
        } else {
            self.base_q.powi(k.min(i32::MAX as usize) as i32)
        }
    }

    /// $\psi(k; \alpha) = e^\alpha [1 - (1 - e^{-\alpha})^k]$ for $k \ge 1$, and $0.0$ for $k == 0$.
    #[inline]
    pub(super) fn psi(&self, k: usize) -> f64 {
        if k == 0 {
            0.0
        } else {
            self.exp_decay * (1.0 - self.pow(k))
        }
    }
}

pub(super) enum PreparedTerm {
    Edges,
    Mutual,
    TwoStar,
    OutStar2,
    InStar2,
    TwoPath,
    Triangles,
    CyclicTriads,
    Gwdegree(DecayLut),
    Gwesp(DecayLut),
    NodeMatch(Vec<u32>),
    NodeCov(Vec<f64>),
    NodeOutCov(Vec<f64>),
    NodeInCov(Vec<f64>),
    AbsDiff(Vec<f64>),
}

pub(super) fn prepare_terms(
    terms: &[ErgmTerm],
    num_nodes: usize,
    directed: bool,
    graph_node_types: Option<&[u16]>,
) -> Result<(Vec<PreparedTerm>, bool)> {
    if num_nodes < 2 {
        return Err(Error::InvalidArgument(
            "ergm requires a graph with num_nodes >= 2".into(),
        ));
    }
    if terms.is_empty() {
        return Err(Error::InvalidArgument(
            "ergm terms list must contain at least one ErgmTerm".into(),
        ));
    }
    if terms.len() > 64 {
        return Err(Error::InvalidArgument(format!(
            "ergm supports at most 64 terms (got {})",
            terms.len()
        )));
    }

    let mut out = Vec::with_capacity(terms.len());
    let mut needs_gwesp = false;

    for term in terms {
        match term {
            ErgmTerm::Edges => out.push(PreparedTerm::Edges),
            ErgmTerm::Mutual => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'mutual' is only valid on directed graphs".into(),
                    ));
                }
                out.push(PreparedTerm::Mutual);
            }
            ErgmTerm::TwoStar => {
                if directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'two_star' is for undirected graphs; use 'ostar2', 'istar2', or 'twopath' on directed graphs".into(),
                    ));
                }
                out.push(PreparedTerm::TwoStar);
            }
            ErgmTerm::OutStar2 => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'ostar2' is only valid on directed graphs".into(),
                    ));
                }
                out.push(PreparedTerm::OutStar2);
            }
            ErgmTerm::InStar2 => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'istar2' is only valid on directed graphs".into(),
                    ));
                }
                out.push(PreparedTerm::InStar2);
            }
            ErgmTerm::TwoPath => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'twopath' is only valid on directed graphs".into(),
                    ));
                }
                out.push(PreparedTerm::TwoPath);
            }
            ErgmTerm::Triangles => out.push(PreparedTerm::Triangles),
            ErgmTerm::CyclicTriads => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'ctriad' is only valid on directed graphs".into(),
                    ));
                }
                out.push(PreparedTerm::CyclicTriads);
            }
            ErgmTerm::Gwdegree { decay } => {
                if !decay.is_finite() || *decay < 0.0 || *decay > 20.0 {
                    return Err(Error::InvalidArgument(format!(
                        "gwdegree decay ({decay}) must be finite and in [0.0, 20.0]"
                    )));
                }
                out.push(PreparedTerm::Gwdegree(DecayLut::new(*decay)));
            }
            ErgmTerm::Gwesp { decay } => {
                if !decay.is_finite() || *decay < 0.0 || *decay > 20.0 {
                    return Err(Error::InvalidArgument(format!(
                        "gwesp decay ({decay}) must be finite and in [0.0, 20.0]"
                    )));
                }
                needs_gwesp = true;
                out.push(PreparedTerm::Gwesp(DecayLut::new(*decay)));
            }
            ErgmTerm::NodeMatch { values, .. } => {
                let cats: Vec<u32> = if let Some(v) = values {
                    if v.len() != num_nodes {
                        return Err(Error::InvalidArgument(format!(
                            "nodematch values length ({}) must equal num_nodes ({num_nodes})",
                            v.len()
                        )));
                    }
                    v.clone()
                } else if let Some(nt) = graph_node_types {
                    if nt.len() != num_nodes {
                        return Err(Error::InvalidArgument(format!(
                            "graph.node_types length ({}) does not match num_nodes ({num_nodes})",
                            nt.len()
                        )));
                    }
                    nt.iter().map(|&t| t as u32).collect()
                } else {
                    return Err(Error::InvalidArgument(
                        "nodematch term requires either explicit `values` or populated `graph.node_types`".into(),
                    ));
                };
                out.push(PreparedTerm::NodeMatch(cats));
            }
            ErgmTerm::NodeCov { values, .. } => {
                validate_f64_cov("nodecov", values, num_nodes)?;
                out.push(PreparedTerm::NodeCov(values.clone()));
            }
            ErgmTerm::NodeOutCov { values, .. } => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'nodeocov' is only valid on directed graphs (use 'nodecov' on undirected graphs)".into(),
                    ));
                }
                validate_f64_cov("nodeocov", values, num_nodes)?;
                out.push(PreparedTerm::NodeOutCov(values.clone()));
            }
            ErgmTerm::NodeInCov { values, .. } => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'nodeicov' is only valid on directed graphs (use 'nodecov' on undirected graphs)".into(),
                    ));
                }
                validate_f64_cov("nodeicov", values, num_nodes)?;
                out.push(PreparedTerm::NodeInCov(values.clone()));
            }
            ErgmTerm::AbsDiff { values, .. } => {
                validate_f64_cov("absdiff", values, num_nodes)?;
                out.push(PreparedTerm::AbsDiff(values.clone()));
            }
        }
    }
    Ok((out, needs_gwesp))
}

fn validate_f64_cov(label: &str, values: &[f64], num_nodes: usize) -> Result<()> {
    if values.len() != num_nodes {
        return Err(Error::InvalidArgument(format!(
            "{label} values length ({}) must equal num_nodes ({num_nodes})",
            values.len()
        )));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArgument(format!(
            "{label} values must not contain NaN or Inf"
        )));
    }
    Ok(())
}
