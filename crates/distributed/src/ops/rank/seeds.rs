//! Keep sorted seed IDs instead of a dense restart vector on the controller.
//! One page or local owner can be initialized independently, even when the
//! same seed occurs repeatedly on a page boundary.
use super::invalid;
use tg_core::{Result, ResultBuffer, Workspace};

pub(crate) struct Seeds {
    ids: ResultBuffer<u32>,
}

impl Seeds {
    pub(crate) fn new(ids: &[u32], nodes: usize) -> Result<Self> {
        if ids.is_empty() {
            return Err(invalid("PPR seeds must not be empty"));
        }
        if ids.iter().any(|&id| id as usize >= nodes) {
            return Err(invalid("PPR seed outside graph"));
        }
        let mut ids = Workspace::local().copy(ids)?;
        ids.sort_unstable();
        Ok(Self {
            ids: ids.into_result()?,
        })
    }

    pub(super) fn weights(&self, start: usize, rows: usize) -> Result<ResultBuffer<f32>> {
        let lo = self.ids.partition_point(|&id| (id as usize) < start);
        let hi = self.ids.partition_point(|&id| (id as usize) < start + rows);
        let mut values = tg_core::process_budget().allocate_output(rows)?;
        for run in self.ids[lo..hi].chunk_by(|a, b| a == b) {
            values[run[0] as usize - start] = (run.len() as f64 / self.ids.len() as f64) as f32;
        }
        Ok(values)
    }
}
