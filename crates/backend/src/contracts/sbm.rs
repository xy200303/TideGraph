//! One typed physical implementation per model version, method and layout.
use crate::{Implementation, SBM_CONTRACT_VERSION, SbmEstimates, SbmMembership, SbmMethod};
use tg_core::{CancellationToken, CsrGraph, DiskGraphCatalog, Result};
use tg_model::BackingKind;

#[derive(Clone, Copy)]
pub enum SbmEntry {
    Csr(fn(&CsrGraph, SbmMembership<'_>, &CancellationToken) -> Result<SbmEstimates>),
    Chunks(
        fn(
            &DiskGraphCatalog,
            SbmMembership<'_>,
            &CancellationToken,
        ) -> Result<(SbmEstimates, usize)>,
    ),
}

#[derive(Clone, Copy)]
pub struct SbmKernel {
    pub contract_version: u16,
    pub name: &'static str,
    pub method: SbmMethod,
    pub entry: SbmEntry,
    /// Temporary arrays excluding result cells, memberships and the active row window.
    pub workspace_bytes: fn(usize) -> Result<usize>,
}

pub(crate) fn sbm_kernel(
    implementations: &[Implementation],
    method: SbmMethod,
    backing: BackingKind,
) -> std::result::Result<SbmKernel, &'static str> {
    let mut matches = implementations
        .iter()
        .filter_map(|implementation| match implementation {
            Implementation::Sbm(kernel)
                if kernel.contract_version == SBM_CONTRACT_VERSION
                    && kernel.method == method
                    && matches!(
                        (backing, kernel.entry),
                        (BackingKind::InMemory, SbmEntry::Csr(_))
                            | (BackingKind::DiskScanned, SbmEntry::Chunks(_))
                    ) =>
            {
                Some(*kernel)
            }
            _ => None,
        });
    let entry = matches
        .next()
        .ok_or("no SBM fit kernel for this model version, method and layout")?;
    if matches.next().is_some() {
        return Err("ambiguous SBM fit registration");
    }
    Ok(entry)
}
