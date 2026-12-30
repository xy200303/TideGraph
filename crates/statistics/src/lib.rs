//! Statistical contracts shared by the planner, physical solvers and language bindings.
mod ergm;
pub use ergm::{
    ErgmFitOpts, ErgmFitResult, ErgmGofBin, ErgmGofOpts, ErgmGofResult, ErgmMethod,
    ErgmSimulateOpts, ErgmTerm, ErgmTermEstimate, validate_ergm_terms,
};
mod sbm;
pub use sbm::{SbmEstimates, SbmMembership, SbmMethod, SbmPair, SbmUnavailable};
