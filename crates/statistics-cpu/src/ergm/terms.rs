use tg_core::{Error, Result, Workspace, WorkspaceBuffer};
use tg_statistics::{ErgmTerm, validate_ergm_terms};

const POW_LUT_LEN: usize = 512;
pub(super) struct DecayLut {
    exp_decay: f64,
    base_q: f64, // 1 - exp(-decay)
    pows: WorkspaceBuffer<f64>,
}

impl DecayLut {
    pub(super) fn new(ws: &Workspace, decay: f64) -> Result<Self> {
        let exp_decay = decay.exp();
        let base_q = if decay == 0.0 {
            0.0
        } else {
            1.0 - (-decay).exp()
        };
        let mut pows = ws.alloc_filled(POW_LUT_LEN, 0f64)?;
        pows[0] = 1.0;
        for k in 1..POW_LUT_LEN {
            pows[k] = if base_q == 0.0 {
                0.0
            } else {
                pows[k - 1] * base_q
            };
        }
        Ok(Self {
            exp_decay,
            base_q,
            pows,
        })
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
    NodeMatch(WorkspaceBuffer<u32>),
    NodeCov(WorkspaceBuffer<f64>),
    NodeOutCov(WorkspaceBuffer<f64>),
    NodeInCov(WorkspaceBuffer<f64>),
    AbsDiff(WorkspaceBuffer<f64>),
}

fn copy_covariate<T: Copy>(ws: &Workspace, values: &[T]) -> Result<WorkspaceBuffer<T>> {
    ws.check_cancelled()?;
    let mut buf = ws.with_capacity::<T>(values.len())?;
    buf.extend_from_slice(values)?;
    Ok(buf)
}

pub(super) fn prepare_terms(
    ws: &Workspace,
    terms: &[ErgmTerm],
    num_nodes: usize,
    directed: bool,
    graph_node_types: Option<&[u16]>,
) -> Result<(WorkspaceBuffer<PreparedTerm>, bool)> {
    ws.check_cancelled()?;
    validate_ergm_terms(terms, num_nodes, directed)?;

    let mut out = ws.with_capacity(terms.len())?;
    let mut needs_gwesp = false;

    for term in terms {
        ws.check_cancelled()?;
        match term {
            ErgmTerm::Edges => out.push(PreparedTerm::Edges)?,
            ErgmTerm::Mutual => out.push(PreparedTerm::Mutual)?,
            ErgmTerm::TwoStar => out.push(PreparedTerm::TwoStar)?,
            ErgmTerm::OutStar2 => out.push(PreparedTerm::OutStar2)?,
            ErgmTerm::InStar2 => out.push(PreparedTerm::InStar2)?,
            ErgmTerm::TwoPath => out.push(PreparedTerm::TwoPath)?,
            ErgmTerm::Triangles => out.push(PreparedTerm::Triangles)?,
            ErgmTerm::CyclicTriads => out.push(PreparedTerm::CyclicTriads)?,
            ErgmTerm::Gwdegree { decay } => {
                out.push(PreparedTerm::Gwdegree(DecayLut::new(ws, *decay)?))?
            }
            ErgmTerm::Gwesp { decay } => {
                needs_gwesp = true;
                out.push(PreparedTerm::Gwesp(DecayLut::new(ws, *decay)?))?;
            }
            ErgmTerm::NodeMatch { values, .. } => {
                let cats = if let Some(v) = values {
                    copy_covariate(ws, v)?
                } else if let Some(nt) = graph_node_types {
                    if nt.len() != num_nodes {
                        return Err(Error::InvalidArgument(format!(
                            "graph.node_types length ({}) does not match num_nodes ({num_nodes})",
                            nt.len()
                        )));
                    }
                    let mut buf = ws.with_capacity::<u32>(num_nodes)?;
                    for (idx, &t) in nt.iter().enumerate() {
                        if (idx & 4095) == 0 {
                            ws.check_cancelled()?;
                        }
                        buf.push(t as u32)?;
                    }
                    buf
                } else {
                    return Err(Error::InvalidArgument(
                        "nodematch term requires either explicit `values` or populated `graph.node_types`".into(),
                    ));
                };
                out.push(PreparedTerm::NodeMatch(cats))?;
            }
            ErgmTerm::NodeCov { values, .. } => {
                out.push(PreparedTerm::NodeCov(copy_covariate(ws, values)?))?;
            }
            ErgmTerm::NodeOutCov { values, .. } => {
                out.push(PreparedTerm::NodeOutCov(copy_covariate(ws, values)?))?;
            }
            ErgmTerm::NodeInCov { values, .. } => {
                out.push(PreparedTerm::NodeInCov(copy_covariate(ws, values)?))?;
            }
            ErgmTerm::AbsDiff { values, .. } => {
                out.push(PreparedTerm::AbsDiff(copy_covariate(ws, values)?))?;
            }
        }
    }
    Ok((out, needs_gwesp))
}
