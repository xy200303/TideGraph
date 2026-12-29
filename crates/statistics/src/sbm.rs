//! Fully observed Bernoulli SBM on a simple undirected graph, with known
//! memberships. Missing group labels and unobserved dyads are not zeros.
use serde::{Deserialize, Serialize};
use tg_core::{Error, Result};

pub const SBM_CONTRACT_VERSION: u16 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SbmMethod {
    AnalyticMle,
}

impl std::str::FromStr for SbmMethod {
    type Err = Error;

    fn from_str(method: &str) -> Result<Self> {
        match method {
            "analytic_mle" => Ok(Self::AnalyticMle),
            _ => Err(Error::InvalidArgument(
                "expected SBM method analytic_mle".into(),
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SbmUnavailable {
    NoDyads,
}

/// Immutable input validated before selecting any implementation.
#[derive(Debug, Clone, Copy)]
pub struct SbmMembership<'a> {
    labels: &'a [u32],
    groups: usize,
}

impl<'a> SbmMembership<'a> {
    pub fn new(labels: &'a [u32], groups: usize, nodes: usize) -> Result<Self> {
        if labels.len() != nodes || groups == 0 || groups > u32::MAX as usize {
            return Err(Error::InvalidArgument(
                "SBM needs one group per vertex and a positive u32 group count".into(),
            ));
        }
        if let Some(node) = labels.iter().position(|&g| g as usize >= groups) {
            return Err(Error::InvalidArgument(format!(
                "SBM group missing or out of range at node {node}"
            )));
        }
        let model = Self { labels, groups };
        model.output_bytes()?;
        Ok(model)
    }
    pub fn validate_graph(
        self,
        nodes: usize,
        directed: bool,
        temporal: bool,
        loops: usize,
    ) -> Result<()> {
        if self.labels.len() != nodes || directed || temporal || loops != 0 {
            return Err(Error::InvalidArgument(
                "SBM requires aligned groups and a static undirected graph without self loops"
                    .into(),
            ));
        }
        Ok(())
    }
    pub fn labels(self) -> &'a [u32] {
        self.labels
    }
    pub fn groups(self) -> usize {
        self.groups
    }
    pub fn pair_count(self) -> Result<usize> {
        self.groups
            .checked_add(1)
            .and_then(|n| self.groups.checked_mul(n))
            .map(|n| n / 2)
            .ok_or_else(overflow)
    }
    pub fn output_bytes(self) -> Result<usize> {
        self.pair_count()?
            .checked_mul(size_of::<SbmPair>())
            .and_then(|bytes| bytes.checked_add(self.groups.checked_mul(size_of::<u64>())?))
            .ok_or_else(overflow)
    }
}

fn overflow() -> Error {
    Error::InvalidArgument("SBM group table size overflow".into())
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SbmPair {
    pub left: u32,
    pub right: u32,
    pub possible_dyads: u64,
    pub observed_edges: u64,
    pub probability: Option<f64>,
    pub reason: Option<SbmUnavailable>,
}

impl SbmPair {
    /// One symmetric cell for each unordered pair of group IDs.
    #[inline]
    fn index(a: u32, b: u32) -> usize {
        let high = a.max(b);
        let high = u64::from(high);
        (high * (high + 1) / 2 + u64::from(a.min(b))) as usize
    }
}

#[derive(Debug, Serialize)]
pub struct SbmEstimates {
    pub group_sizes: Vec<u64>,
    pub pairs: Vec<SbmPair>,
    pub possible_dyads: u64,
    pub observed_edges: u64,
}

impl SbmEstimates {
    pub fn pair(&self, a: usize, b: usize) -> Option<&SbmPair> {
        if a >= self.group_sizes.len() || b >= self.group_sizes.len() {
            return None;
        }
        self.pairs.get(SbmPair::index(
            u32::try_from(a).ok()?,
            u32::try_from(b).ok()?,
        ))
    }

    #[inline]
    pub fn pair_mut(&mut self, a: u32, b: u32) -> Option<&mut SbmPair> {
        if a as usize >= self.group_sizes.len() || b as usize >= self.group_sizes.len() {
            return None;
        }
        self.pairs.get_mut(SbmPair::index(a, b))
    }

    /// A versioned kernel must deliver one complete triangle with coherent
    /// marginals and a distinct representation for unidentifiable parameters.
    pub fn validate(
        &self,
        input: SbmMembership<'_>,
        edges: usize,
        cancel: &tg_core::CancellationToken,
    ) -> Result<()> {
        let invalid = || Error::Internal("SBM implementation violated its result contract".into());
        let n = input.labels().len() as u64;
        if self.group_sizes.len() != input.groups()
            || self.pairs.len() != input.pair_count()?
            || self.observed_edges != edges as u64
            || self.possible_dyads != n * n.saturating_sub(1) / 2
            || self
                .group_sizes
                .iter()
                .try_fold(0u64, |total, x| total.checked_add(*x))
                != Some(n)
        {
            return Err(invalid());
        }
        let mut count = 0u64;
        for (i, pair) in self.pairs.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.check()?;
            }
            let (left, right) = (pair.left as usize, pair.right as usize);
            if left > right || right >= input.groups() || SbmPair::index(pair.left, pair.right) != i
            {
                return Err(invalid());
            }
            let l = self.group_sizes[left];
            let possible = if left == right {
                l * l.saturating_sub(1) / 2
            } else {
                l * self.group_sizes[right]
            };
            if pair.possible_dyads != possible || pair.observed_edges > possible {
                return Err(invalid());
            }
            if possible == 0 {
                if pair.probability.is_some() || pair.reason != Some(SbmUnavailable::NoDyads) {
                    return Err(invalid());
                }
            } else if pair.reason.is_some()
                || !pair.probability.is_some_and(|p| {
                    (0.0..=1.0).contains(&p)
                        && (p - pair.observed_edges as f64 / possible as f64).abs() <= 1e-12
                })
            {
                return Err(invalid());
            }
            count = count.checked_add(pair.observed_edges).ok_or_else(invalid)?;
        }
        if count != self.observed_edges {
            return Err(invalid());
        }
        Ok(())
    }

    pub fn allocated_bytes(&self) -> usize {
        self.pairs.capacity() * size_of::<SbmPair>()
            + self.group_sizes.capacity() * size_of::<u64>()
    }
}
