//! The CPU plugin owns registrations. Model rules and estimation live in
//! tg-statistics and tg-statistics-cpu respectively.
use tg_backend::{Implementation, SBM_CONTRACT_VERSION, SbmEntry, SbmKernel, SbmMethod};
use tg_statistics_cpu::{sbm_analytic_cpu, sbm_analytic_ooc_stream, sbm_workspace_bytes};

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
