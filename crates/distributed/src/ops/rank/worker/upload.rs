//! PPR starts with an empty, private restart column. Restore uses the inactive
//! score generation until the controller validates the entire checkpoint.
//! A retry may repeat a page verbatim but cannot overwrite its contents.
use super::{Column, Kind, Ready, Worker, batch, dangling, identity, invalid, poisoned};
use tg_core::Result;

#[derive(Clone, Copy)]
pub(super) enum Pending {
    Teleport { next: usize },
    Restore { round: u32, next: usize },
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

impl Worker {
    pub(super) fn upload(&self, column: &Column, values: &[f32]) -> Result<Vec<u8>> {
        let _guard = self.writer.lock().map_err(poisoned)?;
        let mut s = self.scores.write().map_err(poisoned)?;
        s.ensure_live()?;
        let round = column.round;
        if s.report.is_some() || s.round != 0 {
            return Err(invalid("late score upload"));
        }
        let rows = self.shard.num_local_nodes;
        let pages = rows.div_ceil(batch::PAGE_ROWS).max(1);
        match column.kind {
            Kind::Teleport(page) if round == 0 => {
                let range = batch::page_range(rows, page)?;
                let next = match s.pending {
                    Some(Pending::Teleport { next }) => next,
                    None => pages,
                    _ => return Err(invalid("cannot mix restart and restore pages")),
                };
                if page > next
                    || values.len() != range.len()
                    || values.iter().any(|v| !(0.0..=1.0).contains(v))
                {
                    return Err(invalid("invalid PPR page order, length or weight"));
                }
                let target = s
                    .input
                    .owned_teleport
                    .as_mut()
                    .ok_or_else(|| invalid("unexpected PPR page"))?;
                if page < next {
                    if !same(&target[range], values) {
                        return Err(invalid("conflicting PPR page"));
                    }
                } else {
                    target[range.clone()].copy_from_slice(values);
                    s.input.owned_values[range].copy_from_slice(values);
                    s.pending = (page + 1 < pages).then_some(Pending::Teleport { next: page + 1 });
                }
                if page + 1 != pages {
                    return Ok(Default::default());
                }
                let scores = &s.input.owned_values;
                Ok(serde_json::to_vec(&Ready {
                    identity: self
                        .checkpoint
                        .then(|| identity(&self.shard, self.kernel.name(), scores)),
                    dangling: dangling(&self.shard, scores),
                })?)
            }
            Kind::Restore(page) if self.checkpoint && round != 0 => {
                let range = batch::page_range(rows, page)?;
                let next = match s.pending {
                    None => 0,
                    Some(Pending::Restore { round: r, next }) if r == round => next,
                    _ => return Err(invalid("conflicting restore generation")),
                };
                if page > next || values.len() != range.len() {
                    return Err(invalid("unexpected restore page order or length"));
                }
                if page < next {
                    if !same(&s.other[range], values) {
                        return Err(invalid("conflicting restore page"));
                    }
                } else {
                    s.other[range].copy_from_slice(values);
                    s.pending = Some(Pending::Restore {
                        round,
                        next: page + 1,
                    });
                }
                Ok(Default::default())
            }
            _ => Err(invalid("unexpected upload kind or generation")),
        }
    }

    pub(super) fn commit_restore(&self, round: u32) -> Result<Vec<u8>> {
        let _guard = self.writer.lock().map_err(poisoned)?;
        let mut s = self.scores.write().map_err(poisoned)?;
        s.ensure_live()?;
        if !self.checkpoint || round == 0 || s.report.is_some() {
            return Err(invalid("unexpected restore commit"));
        }
        if s.round != round {
            let pages = self.shard.num_local_nodes.div_ceil(batch::PAGE_ROWS).max(1);
            if !matches!(s.pending, Some(Pending::Restore {round: r, next}) if r == round && next == pages)
            {
                return Err(invalid("incomplete or stale restore commit"));
            }
            let state = &mut *s;
            std::mem::swap(&mut state.input.owned_values, &mut state.other);
            state.round = round;
            state.pending = None;
        }
        Ok(serde_json::to_vec(&dangling(
            &self.shard,
            &s.input.owned_values,
        ))?)
    }
}
