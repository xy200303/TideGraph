//! Reserve the reusable reader and vocabulary in chunks. The final layout
//! competes with both while pass two is active. Only its live arrays stay pinned.
use crate::{Error, Headroom, Reservation, Resource, ResourceBudget, Result};
use std::sync::Arc;

pub(super) struct Quota {
    pub grant: Reservation,
    ceiling: usize,
}

impl Quota {
    pub fn new(budget: &Arc<ResourceBudget>, raw_limit: Option<usize>) -> Result<Self> {
        let ceiling = budget
            .usage(Resource::Host)?
            .usable_bytes(raw_limit.unwrap_or(usize::MAX));
        Ok(Self {
            grant: budget.reserve(&[])?,
            ceiling,
        })
    }

    pub fn ensure(&mut self, total_bytes: usize) -> Result<()> {
        let held = self.grant.held_bytes(Resource::Host);
        if total_bytes <= held {
            return Ok(());
        }
        if total_bytes > self.ceiling {
            return Err(Error::BudgetExceeded {
                worker: "feature load".into(),
                resource: Resource::Host,
                requested_bytes: total_bytes - held,
                available_bytes: Some(self.ceiling.saturating_sub(held)),
            });
        }
        self.grant.grow_measured(
            &[(Resource::Host, total_bytes - held)],
            Headroom::measure_host,
        )
    }

    pub fn extend(&mut self, extra_bytes: usize) -> Result<()> {
        self.ensure(
            self.grant
                .held_bytes(Resource::Host)
                .saturating_add(extra_bytes),
        )
    }

    pub fn scratch(&mut self, dir: &std::path::Path, bytes: usize) -> Result<()> {
        self.grant
            .grow_measured(&[(Resource::Scratch(0), bytes)], || {
                [(
                    Resource::Scratch(0),
                    Headroom::local(Some(dir)).scratch_bytes.unwrap_or(0),
                )]
            })
    }
}
