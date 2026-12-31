//! Ordered delivery and per-operation resource checks shared by local kernels.
//! A cursor owns result storage. Traversal-only buffers have already been freed.
use super::{ExecutionPlanner, Graph};
use serde::Serialize;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};
use tg_backend::Engine;
use tg_core::{
    CancellationToken, Error, Headroom, Reservation, Resource, Result, ResultBuffer,
    workspace::{PAGE_NODES, PageIo, PageValue, VertexPages},
};

#[derive(Clone, Debug, Default)]
pub struct BatchOptions {
    pub engine: Option<Engine>,
    /// Clone before submitting the job to cancel traversal or delivery.
    pub cancellation: CancellationToken,
    /// Additional per-job ceiling before the worker's memory watermark.
    pub host_limit_bytes: Option<usize>,
    /// Some(0) forbids temporary vertex pages.
    pub scratch_limit_bytes: Option<usize>,
    pub scratch_dir: Option<PathBuf>,
    /// None selects the operator policy. Some(n) starts immediately with
    /// a ceiling of n bytes for decoded blocks. Some(0) disables reuse.
    pub chunk_cache_limit_bytes: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct BatchExecution<P, W> {
    pub plan: P,
    pub work: W,
    /// Paging for the returned vector, including output reads.
    pub io: PageIo,
    pub output_batches: usize,
}

impl<P: Serialize, W: Serialize> BatchExecution<P, W> {
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VertexStorage {
    Resident,
    Paged,
}

pub(super) enum Values<T> {
    Empty,
    Flat(ResultBuffer<T>),
    Paged(Box<VertexPages<T>>),
}

/// An ordered result independent of the source Graph. The mutable borrow
/// prevents reusing a frame while its previous batch is in use.
pub struct BatchCursor<T, P, W> {
    nodes: usize,
    cancellation: CancellationToken,
    values: Values<T>,
    report: BatchExecution<P, W>,
    next_node: usize,
    exhausted: bool,
}

impl<T: PageValue, P, W> BatchCursor<T, P, W> {
    pub(super) fn new(
        nodes: usize,
        values: Values<T>,
        cancellation: CancellationToken,
        plan: P,
        work: W,
    ) -> Self {
        Self {
            nodes,
            values,
            cancellation,
            next_node: 0,
            exhausted: false,
            report: BatchExecution {
                plan,
                work,
                io: PageIo::default(),
                output_batches: 0,
            },
        }
    }

    pub(super) fn consume(
        mut self,
        mut emit: impl FnMut(usize, &[T]) -> Result<()>,
    ) -> Result<BatchExecution<P, W>> {
        while let Some((first, batch)) = self.next_batch()? {
            emit(first, batch)?;
        }
        Ok(self.report)
    }

    /// Returns None at end of stream, including on repeated reads.
    pub fn next_batch(&mut self) -> Result<Option<(usize, &[T])>> {
        if !self.exhausted {
            self.cancellation.check()?;
        }
        let first = self.next_node;
        if first == self.nodes {
            if let Values::Paged(pages) = &self.values {
                self.report.io = pages.stats();
            }
            self.exhausted = true;
            return Ok(None);
        }
        let batch = match &mut self.values {
            Values::Empty => return Err(Error::Internal("missing nonempty result storage".into())),
            Values::Flat(values) => {
                &values[first..first.saturating_add(PAGE_NODES).min(values.len())]
            }
            Values::Paged(pages) => pages.output_page(first / PAGE_NODES)?,
        };
        self.next_node += batch.len();
        self.report.output_batches += 1;
        Ok(Some((first, batch)))
    }

    /// Read final I/O counts after observing the end of stream.
    pub fn report(&self) -> Result<&BatchExecution<P, W>> {
        self.exhausted
            .then_some(&self.report)
            .ok_or_else(|| Error::InvalidArgument("result stream is not exhausted".into()))
    }
}

/// The selected page layout admits its mandatory columns and input window
/// together so a narrower window can be tried before the first callback.
pub(super) fn filled<T: Copy>(
    grant: &mut Reservation,
    nodes: usize,
    value: T,
    cancel: &CancellationToken,
) -> Result<ResultBuffer<T>> {
    let bytes = nodes
        .checked_mul(size_of::<T>())
        .ok_or_else(|| Error::InvalidArgument("column size overflow".into()))?;
    if bytes == 0 {
        return Ok(ResultBuffer::default());
    }
    let mut group = tg_core::WorkspaceLease::from(grant.split(Resource::Host, bytes)?);
    let mut values = group.buffer(nodes)?;
    while values.len() < nodes {
        cancel.check()?;
        values.resize(
            values.len().saturating_add(64 * PAGE_NODES).min(nodes),
            value,
        )?;
    }
    values.into_result()
}

/// Only a locked host admission failure may retry. Shrink the unopened
/// workspace using the measured remainder. Keep the plugin and snapshot
/// bound, and never replay input or user callbacks.
pub(super) fn admit_with_retry<T>(
    job: &mut T,
    reserve: impl Fn(&T) -> Result<Reservation>,
    shrink: impl FnOnce(&mut T, usize) -> Result<bool>,
) -> Result<Reservation> {
    let attempt = reserve(job);
    if let Err(Error::BudgetExceeded {
        resource: Resource::Host,
        available_bytes: Some(available),
        ..
    }) = &attempt
        && shrink(job, *available)?
    {
        return reserve(job);
    }
    attempt
}

impl Graph {
    pub(super) fn batch_planner(&self) -> Result<ExecutionPlanner> {
        Ok(ExecutionPlanner::new(Arc::clone(self.resource_budget())))
    }
}
impl ExecutionPlanner {
    fn batch_headroom(&self, root: Option<&Path>) -> Headroom {
        #[cfg(test)]
        if let Some(fixed) = self.fixed {
            return fixed;
        }
        Headroom::local(root)
    }

    pub(super) fn batch_capacity(&self, limit_bytes: Option<usize>) -> Result<(u8, Option<usize>)> {
        let host = self.budget.usage(Resource::Host)?;
        let available_host_bytes = self
            .budget
            .plannable_host_bytes(self.batch_headroom(None).default_host_bytes())?
            .map(|v| limit_bytes.map_or(v, |cap| v.min(host.usable_bytes(cap))));
        Ok((host.watermark_pct, available_host_bytes))
    }

    pub(super) fn check_batch(
        &self,
        minimum_host_bytes: usize,
        available_host_bytes: Option<usize>,
        scratch_bytes: usize,
        scratch_limit_bytes: Option<usize>,
        root: &Path,
    ) -> Result<()> {
        let check = |resource, requested_bytes, available_bytes: Option<usize>| -> Result<()> {
            if available_bytes.is_none_or(|v| requested_bytes > v) {
                return Err(Error::BudgetExceeded {
                    worker: "local".into(),
                    resource,
                    requested_bytes,
                    available_bytes,
                });
            }
            Ok(())
        };
        check(Resource::Host, minimum_host_bytes, available_host_bytes)?;
        if scratch_bytes > 0 {
            let r = Resource::Scratch(0);
            let available = self
                .budget
                .usage(r)?
                .available_bytes(self.batch_headroom(Some(root)).scratch_bytes)
                .map(|v| v.min(scratch_limit_bytes.unwrap_or(usize::MAX)));
            check(r, scratch_bytes, available)?;
        }
        Ok(())
    }

    pub(super) fn reserve_batch(
        &self,
        minimum_host_bytes: usize,
        scratch_bytes: usize,
        root: &Path,
    ) -> Result<Reservation> {
        self.budget.reserve_measured(
            &[
                (Resource::Host, minimum_host_bytes),
                (Resource::Scratch(0), scratch_bytes),
            ],
            || {
                let now = self.batch_headroom((scratch_bytes > 0).then_some(root));
                [
                    (Resource::Host, now.default_host_bytes().unwrap_or(0)),
                    (Resource::Scratch(0), now.scratch_bytes.unwrap_or(0)),
                ]
            },
        )
    }
}
