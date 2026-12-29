//! Keep decoded Flight or C Stream pages charged until the import releases them.
//! A direct Rust slice remains caller-owned and does not use this buffer.
use super::*;

pub struct ArrowPages {
    batches: Vec<RecordBatch>,
    quota: Reservation,
    planner: ExecutionPlanner,
    page_cap_bytes: usize,
    available_bytes: Option<usize>,
    watermark_pct: u8,
}

impl ArrowPages {
    pub fn new(host_limit_bytes: Option<usize>, page_cap_bytes: usize) -> Result<Self> {
        Self::with_planner(
            &ExecutionPlanner::default(),
            host_limit_bytes,
            page_cap_bytes,
        )
    }

    pub(super) fn with_planner(
        planner: &ExecutionPlanner,
        host_limit_bytes: Option<usize>,
        page_cap_bytes: usize,
    ) -> Result<Self> {
        let budget = planner.worker_budget();
        let usage = budget.usage(Resource::Host)?;
        Ok(Self {
            batches: Vec::new(),
            planner: planner.clone(),
            quota: budget.reserve(&[])?,
            page_cap_bytes,
            available_bytes: host_limit_bytes.map(|raw| usage.usable_bytes(raw)),
            watermark_pct: usage.watermark_pct,
        })
    }

    pub fn as_slice(&self) -> &[RecordBatch] {
        &self.batches
    }

    pub fn push(&mut self, batch: RecordBatch) -> Result<()> {
        // Include empty batches and the temporary capacity during Vec growth.
        let bytes = batch
            .get_array_memory_size()
            .saturating_add(4 * size_of::<RecordBatch>());
        let cap = self
            .page_cap_bytes
            .checked_sub(bytes)
            .ok_or_else(|| Error::BudgetExceeded {
                worker: "Arrow pages".into(),
                resource: Resource::Host,
                requested_bytes: bytes,
                available_bytes: Some(self.page_cap_bytes),
            })?;
        self.reserve_workspace(bytes)?;
        self.page_cap_bytes = cap;
        self.batches
            .try_reserve(1)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        self.batches.push(batch);
        Ok(())
    }

    /// Extra allocations (e.g. delta records) must not outlive the pages.
    pub fn reserve_workspace(&mut self, bytes: usize) -> Result<()> {
        if self.available_bytes.is_some_and(|n| n < bytes) {
            return Err(Error::BudgetExceeded {
                worker: "Arrow import".into(),
                resource: Resource::Host,
                requested_bytes: bytes,
                available_bytes: self.available_bytes,
            });
        }
        self.quota.grow_measured(&[(Resource::Host, bytes)], || {
            [(
                Resource::Host,
                self.planner
                    .observe(None)
                    .host_bytes(PreflightOpts::default().reserve_bytes)
                    .unwrap_or(0),
            )]
        })?;
        if let Some(n) = &mut self.available_bytes {
            *n -= bytes;
        }
        Ok(())
    }

    /// Invert the watermark so that the planner sees exactly the remaining
    /// capacity after its usual integer rounding.
    pub fn remaining_host_limit_bytes(&self) -> Option<usize> {
        self.available_bytes
            .map(|n| (n as u128 * 100).div_ceil(u128::from(self.watermark_pct)) as usize)
    }
}
