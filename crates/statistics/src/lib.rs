//! Statistical contracts shared by the planner, physical solvers and language bindings.
mod ergm;
pub use ergm::{
    ErgmFitOpts, ErgmFitResult, ErgmGofBin, ErgmGofOpts, ErgmGofResult, ErgmMethod,
    ErgmSimulateOpts, ErgmTerm, ErgmTermEstimate,
};
mod sbm;
pub use sbm::{
    SBM_CONTRACT_VERSION, SbmEstimates, SbmMembership, SbmMethod, SbmPair, SbmUnavailable,
};
