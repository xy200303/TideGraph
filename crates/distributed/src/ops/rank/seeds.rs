//! Keep sorted seed IDs instead of a dense restart vector on the controller.
//! One page or local owner can be initialized independently, even when the
//! same seed occurs repeatedly on a page boundary.
use super::{invalid, reserve};
use tg_core::{Reservation, Result};

pub(crate) struct Seeds {
    ids: Vec<u32>,
    _quota: Reservation,
}

impl Seeds {
    pub(crate) fn new(ids: &[u32], nodes: usize) -> Result<Self> {
        if ids.is_empty() {
            return Err(invalid("PPR seeds must not be empty"));
        }
        if ids.iter().any(|&id| id as usize >= nodes) {
            return Err(invalid("PPR seed outside graph"));
        }
        let quota = reserve(size_of_val(ids))?;
        let mut ids = ids.to_vec();
        ids.sort_unstable();
        Ok(Self { ids, _quota: quota })
    }

    /// The caller holds the reservation for the output slice.
    pub(super) fn weights(&self, start: usize, rows: usize) -> Vec<f32> {
        let lo = self.ids.partition_point(|&id| (id as usize) < start);
        let hi = self.ids.partition_point(|&id| (id as usize) < start + rows);
        let mut values = vec![0.; rows];
        for run in self.ids[lo..hi].chunk_by(|a, b| a == b) {
            values[run[0] as usize - start] = (run.len() as f64 / self.ids.len() as f64) as f32;
        }
        values
    }
}
