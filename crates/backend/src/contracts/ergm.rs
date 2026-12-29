//! Typed ERGM execution contracts for parameter fitting, simulation, and goodness-of-fit.
use crate::{
    AnalyticsOp, ERGM_CONTRACT_VERSION, ErgmFitOpts, ErgmFitResult, ErgmGofOpts, ErgmGofResult,
    ErgmMethod, ErgmSimulateOpts, Implementation,
};
use tg_core::{CsrGraph, Result, Workspace};

#[derive(Clone, Copy)]
pub enum ErgmEntry {
    FitCsr(fn(&CsrGraph, &Workspace, &ErgmFitOpts) -> Result<ErgmFitResult>),
    SimulateCsr(fn(&CsrGraph, &Workspace, &ErgmSimulateOpts) -> Result<CsrGraph>),
    GofCsr(fn(&CsrGraph, &Workspace, &ErgmGofOpts) -> Result<ErgmGofResult>),
}

impl ErgmEntry {
    pub fn matches_operation(self, op: AnalyticsOp, method: Option<ErgmMethod>) -> bool {
        matches!(
            (op, method, self),
            (AnalyticsOp::ErgmFit, Some(_), Self::FitCsr(_))
                | (AnalyticsOp::ErgmSimulate, None, Self::SimulateCsr(_))
                | (AnalyticsOp::ErgmGof, None, Self::GofCsr(_))
        )
    }
}

#[derive(Clone, Copy)]
pub struct ErgmKernel {
    pub contract_version: u16,
    pub name: &'static str,
    pub op: AnalyticsOp,
    pub method: Option<ErgmMethod>,
    pub entry: ErgmEntry,
}

pub(crate) fn ergm_kernel(
    implementations: &[Implementation],
    op: AnalyticsOp,
    method: Option<ErgmMethod>,
) -> std::result::Result<Option<ErgmKernel>, &'static str> {
    let mut native_for_op = false;
    let mut found: Option<ErgmKernel> = None;
    for implementation in implementations {
        let Implementation::Ergm(kernel) = implementation else {
            continue;
        };
        if kernel.op != op {
            continue;
        }
        native_for_op = true;
        if kernel.contract_version == ERGM_CONTRACT_VERSION
            && kernel.method == method
            && kernel.entry.matches_operation(op, method)
        {
            if found.is_some() {
                return Err("ambiguous ERGM registration");
            }
            found = Some(*kernel);
        }
    }
    match (found, native_for_op) {
        (Some(kernel), _) => Ok(Some(kernel)),
        (None, true) => Err("no ERGM kernel for this model version, operation and method"),
        (None, false) => Ok(None),
    }
}
