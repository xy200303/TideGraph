mod options;
mod term;
pub const ERGM_CONTRACT_VERSION: u16 = 1;
pub use options::{
    ErgmFitOpts, ErgmFitResult, ErgmGofBin, ErgmGofOpts, ErgmGofResult, ErgmMethod,
    ErgmSimulateOpts, ErgmTermEstimate, validate_ergm_terms,
};
pub use term::ErgmTerm;
