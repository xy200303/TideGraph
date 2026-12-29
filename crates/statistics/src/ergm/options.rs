use super::term::ErgmTerm;
use serde::{Deserialize, Serialize};

/// Estimation is a user choice. Physical backend selection never changes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErgmMethod {
    Mple,
    McmcMle,
}

impl ErgmMethod {
    pub fn parse_str(raw: &str) -> tg_core::Result<Self> {
        match raw {
            "mple" => Ok(Self::Mple),
            "mcmc_mle" => Ok(Self::McmcMle),
            _ => Err(tg_core::Error::InvalidArgument(
                "ERGM method must be mple or mcmc_mle".into(),
            )),
        }
    }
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
fn default_simulation_burn_in() -> usize {
    25_000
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
#[serde(deny_unknown_fields)]
pub struct ErgmFitOpts {
    /// Ordered list of sufficient-statistic terms $g_1(y), \dots, g_p(y)$.
    pub terms: Vec<ErgmTerm>,
    /// Required estimator, also required in JSON.
    pub method: ErgmMethod,
    /// Negative-to-positive dyad sampling ratio $m$ for Case-Control MPLE (`0` forces 100% dyad scan).
    #[serde(default)]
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
    /// Enumerate every dyad unless sampling is explicitly requested.
    pub fn new(terms: Vec<ErgmTerm>, method: ErgmMethod) -> Self {
        Self {
            terms,
            method,
            neg_sample_ratio: 0,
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

/// Complete statistical output of `AnalyticsPlugin::ergm_fit`.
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
#[serde(deny_unknown_fields)]
pub struct ErgmSimulateOpts {
    /// Sufficient-statistic terms $g_1(y), \dots, g_p(y)$.
    pub terms: Vec<ErgmTerm>,
    /// Parameter vector $\theta \in \mathbb{R}^p$ (`theta.len() == terms.len()`).
    pub theta: Vec<f64>,
    /// Number of TNT Metropolis-Hastings proposals before emitting the simulated graph.
    #[serde(default = "default_simulation_burn_in")]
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
            burn_in: default_simulation_burn_in(),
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
#[serde(deny_unknown_fields)]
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

    /// Validate ERGM GOF parameters and term shapes before binding or reading topology.
    pub fn validate_shape(&self, num_nodes: usize, directed: bool) -> tg_core::Result<()> {
        if self.theta.len() != self.terms.len() {
            return Err(tg_core::Error::InvalidArgument(format!(
                "ergm_gof theta length ({}) must match terms length ({})",
                self.theta.len(),
                self.terms.len()
            )));
        }
        if self.theta.iter().any(|v| !v.is_finite()) {
            return Err(tg_core::Error::InvalidArgument(
                "ergm_gof theta must not contain NaN or Inf".into(),
            ));
        }
        if self.nsim < 2 {
            return Err(tg_core::Error::InvalidArgument(format!(
                "ergm_gof requires nsim >= 2 (got {})",
                self.nsim
            )));
        }
        validate_ergm_terms(&self.terms, num_nodes, directed)
    }
}

impl ErgmFitOpts {
    /// Validate ERGM fit parameters and term shapes before binding or reading topology.
    pub fn validate_shape(&self, num_nodes: usize, directed: bool) -> tg_core::Result<()> {
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(tg_core::Error::InvalidArgument(format!(
                "ergm tol ({}) must be finite and > 0.0",
                self.tol
            )));
        }
        if !self.l2_penalty.is_finite() || self.l2_penalty < 0.0 {
            return Err(tg_core::Error::InvalidArgument(format!(
                "ergm l2_penalty ({}) must be finite and >= 0.0",
                self.l2_penalty
            )));
        }
        validate_ergm_terms(&self.terms, num_nodes, directed)
    }
}

impl ErgmSimulateOpts {
    /// Validate ERGM simulation parameters and term shapes before binding or reading topology.
    pub fn validate_shape(&self, num_nodes: usize, directed: bool) -> tg_core::Result<()> {
        if self.theta.len() != self.terms.len() {
            return Err(tg_core::Error::InvalidArgument(format!(
                "ergm_simulate theta length ({}) must match terms length ({})",
                self.theta.len(),
                self.terms.len()
            )));
        }
        if self.theta.iter().any(|v| !v.is_finite()) {
            return Err(tg_core::Error::InvalidArgument(
                "ergm_simulate theta must not contain NaN or Inf".into(),
            ));
        }
        validate_ergm_terms(&self.terms, num_nodes, directed)
    }
}

/// Validate ERGM model term count, direction compatibility, curved decay bounds, and explicit
/// covariate lengths/finiteness against `(num_nodes, directed)`.
pub fn validate_ergm_terms(
    terms: &[ErgmTerm],
    num_nodes: usize,
    directed: bool,
) -> tg_core::Result<()> {
    use tg_core::Error;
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
    let check_cov = |label: &str, values: &[f64]| -> tg_core::Result<()> {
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
    };
    for term in terms {
        match term {
            ErgmTerm::Edges | ErgmTerm::Triangles => {}
            ErgmTerm::Mutual => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'mutual' is only valid on directed graphs".into(),
                    ));
                }
            }
            ErgmTerm::TwoStar => {
                if directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'two_star' is for undirected graphs; use 'ostar2', 'istar2', or 'twopath' on directed graphs".into(),
                    ));
                }
            }
            ErgmTerm::OutStar2 => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'ostar2' is only valid on directed graphs".into(),
                    ));
                }
            }
            ErgmTerm::InStar2 => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'istar2' is only valid on directed graphs".into(),
                    ));
                }
            }
            ErgmTerm::TwoPath => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'twopath' is only valid on directed graphs".into(),
                    ));
                }
            }
            ErgmTerm::CyclicTriads => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'ctriad' is only valid on directed graphs".into(),
                    ));
                }
            }
            ErgmTerm::Gwdegree { decay } => {
                if !decay.is_finite() || *decay < 0.0 || *decay > 20.0 {
                    return Err(Error::InvalidArgument(format!(
                        "gwdegree decay ({decay}) must be finite and in [0.0, 20.0]"
                    )));
                }
            }
            ErgmTerm::Gwesp { decay } => {
                if !decay.is_finite() || *decay < 0.0 || *decay > 20.0 {
                    return Err(Error::InvalidArgument(format!(
                        "gwesp decay ({decay}) must be finite and in [0.0, 20.0]"
                    )));
                }
            }
            ErgmTerm::NodeMatch {
                values: Some(v), ..
            } => {
                if v.len() != num_nodes {
                    return Err(Error::InvalidArgument(format!(
                        "nodematch values length ({}) must equal num_nodes ({num_nodes})",
                        v.len()
                    )));
                }
            }
            ErgmTerm::NodeMatch { values: None, .. } => {}
            ErgmTerm::NodeCov { values, .. } => check_cov("nodecov", values)?,
            ErgmTerm::NodeOutCov { values, .. } => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'nodeocov' is only valid on directed graphs (use 'nodecov' on undirected graphs)".into(),
                    ));
                }
                check_cov("nodeocov", values)?;
            }
            ErgmTerm::NodeInCov { values, .. } => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'nodeicov' is only valid on directed graphs (use 'nodecov' on undirected graphs)".into(),
                    ));
                }
                check_cov("nodeicov", values)?;
            }
            ErgmTerm::AbsDiff { values, .. } => check_cov("absdiff", values)?,
        }
    }
    Ok(())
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

/// Complete Goodness-of-Fit diagnostic report produced by `AnalyticsPlugin::ergm_gof`.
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
