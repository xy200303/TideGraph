//! An incoming traversal can borrow a shared CSC and a private hit mask.
//! Undirected CSR already contains both directions.
use crate::{CsrGraph, Error, IncomingCscIndex, Resource, Result, ResultBuffer};
use std::sync::Arc;

pub struct PullWorkspace {
    pub incoming: Option<Arc<IncomingCscIndex>>,
    pub hits: ResultBuffer<u64>,
}

impl CsrGraph {
    /// Budget pressure only disables the optional pull phase. Invalid
    /// topology or failure to construct the index must still reach the caller.
    pub fn try_pull_workspace(&self) -> Result<Option<PullWorkspace>> {
        let words = self.num_nodes.div_ceil(64);
        let admit = if self.directed {
            self.incoming_csc_with_workspace(words * size_of::<u64>())
                .map(|(index, quota)| (Some(index), quota))
        } else {
            self.resource_budget()
                .reserve_output::<u64>(words)
                .map(|quota| (None, quota))
        };
        let (incoming, quota) = match admit {
            Ok(grant) => grant,
            Err(Error::BudgetExceeded {
                resource: Resource::Host,
                ..
            }) => return Ok(None),
            Err(err) => return Err(err),
        };
        let mut hits = Vec::new();
        if hits.try_reserve_exact(words).is_err() {
            return Ok(None);
        }
        hits.resize(words, 0);
        Ok(Some(PullWorkspace {
            incoming,
            hits: quota.into_buffer(hits)?,
        }))
    }
}
