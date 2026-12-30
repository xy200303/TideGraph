//! One typed physical implementation per method and layout.
use crate::{Implementation, SbmEstimates, SbmMembership, SbmMethod};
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

impl SbmEntry {
    pub(crate) fn backing(self) -> BackingKind {
        match self {
            Self::Csr(_) => BackingKind::InMemory,
            Self::Chunks(_) => BackingKind::DiskScanned,
        }
    }
}

#[derive(Clone, Copy)]
pub struct SbmKernel {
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
                if kernel.method == method && kernel.entry.backing() == backing =>
            {
                Some(*kernel)
            }
            _ => None,
        });
    let entry = matches
        .next()
        .ok_or("no SBM fit kernel for this method and layout")?;
    if matches.next().is_some() {
        return Err("ambiguous SBM fit registration");
    }
    Ok(entry)
}
