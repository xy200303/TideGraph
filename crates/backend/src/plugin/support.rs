//! Backend execution tier, capability support descriptors, and mathematical precision contracts.

use serde::{Deserialize, Serialize};

/// Execution tier of a registered plugin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendTier {
    /// Local multi-core CPU (`cpu`, `cpu_simd`, `cpu_roaring`).
    LocalCpu,
    /// Local physical GPU (`wgpu`, `cuda`).
    LocalGpu,
    /// Dynamically attached host-language or external C plugin.
    ExternalPlugin,
    /// Multi-worker distributed cluster (`graphscope`, `distributed`).
    Distributed,
}

impl BackendTier {
    /// Canonical tier label for JSON introspection.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LocalCpu => "local_cpu",
            Self::LocalGpu => "local_gpu",
            Self::ExternalPlugin => "external_plugin",
            Self::Distributed => "distributed",
        }
    }
}

/// Capability level declared by a plugin for a specific operator and storage residency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    /// Fully supported for all valid parameters.
    Full,
    /// Supported under a documented constraint (e.g. `"k_samples = Some(K) only"` or `"undirected only"`).
    Partial(&'static str),
    /// Unsupported on this backend, with a concrete actionable reason.
    None(&'static str),
}

impl Support {
    /// True if `Full` or `Partial`.
    #[inline]
    pub fn is_supported(self) -> bool {
        !matches!(self, Self::None(_))
    }

    /// Return the human-readable reason when `None`.
    #[inline]
    pub fn unsupported_reason(self) -> Option<&'static str> {
        match self {
            Self::None(reason) => Some(reason),
            _ => None,
        }
    }
}

/// Mathematical precision & optimality guarantee class of a TideGraph operator.
///
/// Explicitly distinguishes polynomial-time exact algorithms from numerical fixed-point iterations,
/// parameter-controlled sampling/quantization modes, bounded-ratio NP-hard approximations,
/// local-search heuristics, and composite/MCMC statistical estimators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpPrecision {
    /// Exact combinatorial or algebraic solution (floating-point weights subject only to IEEE-754 rounding).
    Exact,
    /// Fixed-point / spectral power iteration converging to user-specified residual `tol` (`iterations` & `residual_l1` reported).
    IterativeConvergent,
    /// Exact by default (`k_samples = None` or `precision = F32`), switching to unbiased statistical sampling
    /// or `f16` quantization only when explicitly requested by caller parameters.
    ExactOrSampled,
    /// Polynomial-time bounded-factor approximation to an NP-hard optimization problem (e.g. KMB $2(1 - 1/|L|)$ `steiner_tree`).
    ApproximationBound,
    /// Greedy or multi-level local-move heuristic without global NP-hard optimality guarantee
    /// (e.g. `greedy_coloring`, `leiden`, `louvain`, `lpa`, `build_minhash`).
    Heuristic,
    /// Statistical likelihood / Markov chain estimator (`ergm_fit` MPLE / Case-Control MPLE / TNT MCMLE & `ergm_simulate`).
    StatisticalEstimator,
}

impl OpPrecision {
    /// Canonical snake_case precision category label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::IterativeConvergent => "iterative_convergent",
            Self::ExactOrSampled => "exact_or_sampled",
            Self::ApproximationBound => "approximation_bound",
            Self::Heuristic => "heuristic",
            Self::StatisticalEstimator => "statistical_estimator",
        }
    }

    /// True if default parameters produce a non-heuristic exact or tolerance-convergent solution.
    pub fn is_exact_by_default(self) -> bool {
        matches!(
            self,
            Self::Exact | Self::IterativeConvergent | Self::ExactOrSampled
        )
    }
}
