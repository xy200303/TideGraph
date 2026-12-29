//! Mathematical ground-truth parity suite for TideGraph's native Exponential Random Graph Model
//! (`ergm_fit` & `ergm_simulate`) and operator precision metadata (`OpPrecision`):
//! 1. Exact brute-force $g(y^+_{ij}) - g(y^-_{ij})$ sufficient-statistic & change-statistic identity
//!    across all 15 undirected and directed `ErgmTerm` variants;
//! 2. Classical Florentine Renaissance Families marriage network ($N = 16$) full-dyad `exact_mple`
//!    verified to `< 1e-9` against an independent `f64` Newton-Raphson logistic regression oracle;
//! 3. Raftery Case-Control offset-corrected `sampled_mple` unbiased parameter recovery on a
//!    2,000-node clustered network ($1,999,000$ dyads) vs exact full-dyad MPLE;
//! 4. Exact $2^{10} = 1,024$-graph partition-function enumeration oracle on $N = 5$ verifying
//!    Tie-No-Tie (`TNT`) MCMC stationary expectations, exact analytical MLE recovery via `mcmc_mle`,
//!    and thermodynamic bridge log-likelihood accuracy;
//! 5. Directed reciprocity + transitive `GWESP` + homophily simulation & parameter recovery;
//! 6. `OpPrecision` classification audit & strict explicit-GPU fail-fast contract.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod ergm;
mod ergm_contract;
mod ergm_observation;
mod ergm_runtime;
