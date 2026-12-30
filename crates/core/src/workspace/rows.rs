//! Mutable adjacency rows. All row payloads draw from one reservation per table.
use super::{Workspace, WorkspaceBuffer, WorkspaceLease};
use crate::{Error, Headroom, Resource::Host, Result};
use std::ops::Deref;

pub struct WorkspaceRows {
    rows: WorkspaceBuffer<Vec<u32>>,
    pool: WorkspaceLease,
    used_bytes: usize,
}

impl Workspace {
    /// Pre-admit the initial payload once. Empty rows have no payload allocation.
    pub fn adjacency_rows(&self, count: usize, initial_entries: usize) -> Result<WorkspaceRows> {
        let mut rows = self.with_capacity(count)?;
        let pool = self.lease_bytes(bytes(initial_entries)?)?;
        for i in 0..count {
            if i % 4096 == 0 {
                self.check_cancelled()?;
            }
            rows.push(Vec::new())?;
        }
        Ok(WorkspaceRows {
            rows,
            pool,
            used_bytes: 0,
        })
    }
}

fn bytes(entries: usize) -> Result<usize> {
    entries.checked_mul(size_of::<u32>()).ok_or_else(overflow)
}

fn overflow() -> Error {
    Error::InvalidArgument("adjacency capacity overflow".into())
}

impl Deref for WorkspaceRows {
    type Target = [Vec<u32>];
    fn deref(&self) -> &Self::Target {
        &self.rows
    }
}

impl WorkspaceRows {
    /// Immutable access is unrestricted. Growth must include the old row in the peak.
    pub fn extend(&mut self, row: usize, values: &[u32]) -> Result<()> {
        self.prepare(row, values.len())?;
        self.rows[row].extend_from_slice(values);
        Ok(())
    }

    pub fn prepare_insert(&mut self, row: usize) -> Result<()> {
        self.prepare(row, 1)
    }

    /// Prepare both endpoints before editing either one.
    pub fn insert_reserved(&mut self, row: usize, pos: usize, value: u32) -> Result<()> {
        let target = &mut self.rows[row];
        if target.len() == target.capacity() || pos > target.len() {
            return Err(Error::Internal("invalid reserved row insertion".into()));
        }
        target.insert(pos, value);
        Ok(())
    }

    pub fn remove(&mut self, row: usize, pos: usize) {
        self.rows[row].remove(pos);
    }

    /// Only unused pool headroom can be returned. Empty rows may still own capacity.
    pub fn trim_spare(&mut self) -> Result<()> {
        if self.pool.reserved_bytes() > self.used_bytes {
            self.pool.quota.shrink_host_to(self.used_bytes)?;
        }
        Ok(())
    }

    fn prepare(&mut self, index: usize, additional: usize) -> Result<()> {
        let row = &mut self.rows[index];
        let minimum = row.len().checked_add(additional).ok_or_else(overflow)?;
        let old = row.capacity();
        if minimum <= old {
            return Ok(());
        }

        let previous = self.pool.reserved_bytes();
        let spare = previous - self.used_bytes;
        let required = bytes(minimum)?;
        let preferred = minimum.max(old.saturating_mul(2));
        // Amortize grants across rows. A speculative refill may never evict another cache.
        if required > spare {
            let refill = bytes(preferred)?
                .saturating_sub(spare)
                .max(previous.clamp(256, 64 * 1024));
            match self
                .pool
                .quota
                .grow_spare(&[(Host, refill)], Headroom::measure_host)
            {
                Ok(()) => {}
                Err(Error::BudgetExceeded { .. }) => {
                    self.pool
                        .quota
                        .grow_measured(&[(Host, required - spare)], Headroom::measure_host)?;
                }
                Err(err) => return Err(err),
            }
        }
        let available = self.pool.reserved_bytes() - self.used_bytes;
        let expanded = preferred > minimum
            && bytes(preferred)? <= available
            && row.try_reserve_exact(preferred - row.len()).is_ok();
        if !expanded && let Err(err) = row.try_reserve_exact(additional) {
            self.pool.quota.shrink_host_to(previous)?;
            return Err(Error::Runtime(format!(
                "adjacency allocation failed: {err}"
            )));
        }
        self.used_bytes += bytes(row.capacity() - old)?;
        Ok(())
    }
}
