//! A streamed removal owns one pair of sorted identity arrays. Arrow pages
//! are dropped as soon as their triples have been projected into the arrays.
use super::{Arc, EdgeIdentity, Error, MicroDeltaSegment, Result};
use crate::{EdgeTargets, Headroom, RecordBatch, Reservation, Resource::Host, ResourceBudget};

pub struct RemovalBatch {
    segment: MicroDeltaSegment,
    remaining_rows: usize,
    page_limit_bytes: usize,
    budget: Arc<ResourceBudget>,
    quota: Reservation,
}

fn over_limit(requested_bytes: usize, available_bytes: usize) -> Error {
    Error::BudgetExceeded {
        worker: "edge removal".into(),
        resource: Host,
        requested_bytes,
        available_bytes: Some(available_bytes),
    }
}

impl RemovalBatch {
    /// Input rows are logical occurrences, before expanding undirected mirrors.
    pub fn new(
        seq_id: i64,
        directed: bool,
        expected_rows: usize,
        budget: Arc<ResourceBudget>,
        host_limit_bytes: usize,
    ) -> Result<Self> {
        if expected_rows == 0 {
            return Err(Error::InvalidArgument("edge removal batch is empty".into()));
        }
        let cap = budget.usage(Host)?.usable_bytes(host_limit_bytes);
        let overflow = || over_limit(usize::MAX, cap);
        let entries = expected_rows
            .checked_mul(if directed { 1 } else { 2 })
            .ok_or_else(overflow)?;
        // Two orientations plus touched-row bitmaps. After sealing, the
        // parent reserves its own validation space for large parallel groups.
        let workspace = entries
            .checked_mul(2 * size_of::<EdgeIdentity>() + 256)
            .and_then(|n| n.checked_add(4096))
            .ok_or_else(overflow)?;
        let page_limit_bytes = cap
            .checked_sub(workspace)
            .ok_or_else(|| over_limit(workspace, cap))?;
        let quota = budget.reserve_measured(&[(Host, workspace)], Headroom::measure_host)?;
        let mut segment = MicroDeltaSegment::build(seq_id, &[], &[], &[], directed)?;
        for ids in [&mut segment.removed_edges, &mut segment.rev_removed_edges] {
            ids.try_reserve_exact(entries)
                .map_err(|_| over_limit(workspace, cap))?;
        }
        Ok(Self {
            segment,
            remaining_rows: expected_rows,
            page_limit_bytes,
            budget,
            quota,
        })
    }

    /// Consuming self ensures a malformed late page cannot leave a publishable prefix.
    pub fn push(mut self, page: RecordBatch) -> Result<Self> {
        self.remaining_rows = self
            .remaining_rows
            .checked_sub(page.num_rows())
            .ok_or_else(|| Error::InvalidArgument("edge removals exceed expected_rows".into()))?;
        let bytes = page
            .get_array_memory_size()
            .saturating_add(size_of::<RecordBatch>());
        if bytes > self.page_limit_bytes {
            return Err(over_limit(bytes, self.page_limit_bytes));
        }
        let _page = self
            .budget
            .reserve_measured(&[(Host, bytes)], Headroom::measure_host)?;
        self.segment
            .extend_removals(EdgeTargets::from_batch(&page)?)?;
        drop(page);
        Ok(self)
    }

    pub fn finish(self) -> Result<MicroDeltaSegment> {
        if self.remaining_rows != 0 {
            return Err(Error::InvalidArgument(
                "incomplete edge removal stream".into(),
            ));
        }
        let mut segment = self.segment.finish_removals()?;
        let bytes = size_of::<MicroDeltaSegment>().saturating_add(segment.estimated_heap_bytes());
        segment.removal_lease = Some(self.quota.into_resident(bytes)?);
        Ok(segment)
    }
}
