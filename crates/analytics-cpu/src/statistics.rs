//! The CPU plugin owns registrations. Model rules and estimation live in
//! tg-statistics and tg-statistics-cpu respectively.
use tg_backend::{
    AnalyticsOp, ERGM_CONTRACT_VERSION, ErgmEntry, ErgmKernel, ErgmMethod, Implementation,
    SBM_CONTRACT_VERSION, SbmEntry, SbmKernel, SbmMethod,
};
use tg_statistics_cpu::{
    compute_ergm_gof_cpu, compute_ergm_mcmc_mle_cpu, compute_ergm_mple_cpu,
    compute_ergm_simulate_cpu, sbm_analytic_cpu, sbm_analytic_ooc_stream, sbm_workspace_bytes,
};

pub(super) const SBM_CSR: Implementation = Implementation::Sbm(SbmKernel {
    contract_version: SBM_CONTRACT_VERSION,
    name: "sbm_analytic_cpu",
    method: SbmMethod::AnalyticMle,
    entry: SbmEntry::Csr(sbm_analytic_cpu),
    workspace_bytes: sbm_workspace_bytes,
});
pub(super) const SBM_CHUNKS: Implementation = Implementation::Sbm(SbmKernel {
    contract_version: SBM_CONTRACT_VERSION,
    name: "sbm_analytic_ooc_stream",
    method: SbmMethod::AnalyticMle,
    entry: SbmEntry::Chunks(sbm_analytic_ooc_stream),
    workspace_bytes: sbm_workspace_bytes,
});
pub(super) const ERGM_MPLE_CSR: Implementation = Implementation::Ergm(ErgmKernel {
    contract_version: ERGM_CONTRACT_VERSION,
    name: "ergm_mple_cpu",
    op: AnalyticsOp::ErgmFit,
    method: Some(ErgmMethod::Mple),
    entry: ErgmEntry::FitCsr(compute_ergm_mple_cpu),
});
pub(super) const ERGM_MCMCMLE_CSR: Implementation = Implementation::Ergm(ErgmKernel {
    contract_version: ERGM_CONTRACT_VERSION,
    name: "ergm_mcmc_mle_cpu",
    op: AnalyticsOp::ErgmFit,
    method: Some(ErgmMethod::McmcMle),
    entry: ErgmEntry::FitCsr(compute_ergm_mcmc_mle_cpu),
});
pub(super) const ERGM_SIMULATE_CSR: Implementation = Implementation::Ergm(ErgmKernel {
    contract_version: ERGM_CONTRACT_VERSION,
    name: "ergm_simulate_cpu",
    op: AnalyticsOp::ErgmSimulate,
    method: None,
    entry: ErgmEntry::SimulateCsr(compute_ergm_simulate_cpu),
});
pub(super) const ERGM_GOF_CSR: Implementation = Implementation::Ergm(ErgmKernel {
    contract_version: ERGM_CONTRACT_VERSION,
    name: "ergm_gof_cpu",
    op: AnalyticsOp::ErgmGof,
    method: None,
    entry: ErgmEntry::GofCsr(compute_ergm_gof_cpu),
});
