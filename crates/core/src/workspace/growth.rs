//! Shared growth policy for task buffers and priority queues. Only capacity misses enter here.
use crate::{Error, Headroom, Reservation, Resource::Host, Result};
use std::collections::TryReserveError;

pub(super) fn reserve(
    quota: &mut Reservation,
    width: usize,
    minimum: usize,
    preferred: usize,
    mut allocate: impl FnMut(usize) -> std::result::Result<usize, TryReserveError>,
) -> Result<()> {
    let bytes = |count: usize| {
        count
            .checked_mul(width)
            .filter(|&n| n <= isize::MAX as usize)
    };
    let required = bytes(minimum)
        .ok_or_else(|| Error::InvalidArgument("workspace capacity overflow".into()))?;
    let previous = quota.held_bytes(Host);
    // The old allocation remains charged until try_reserve_exact has succeeded.
    // An optional growth must neither evict another task's data nor fail the job.
    if preferred > minimum
        && let Some(extra) = bytes(preferred)
    {
        match quota.grow_spare(&[(Host, extra)], Headroom::measure_host) {
            Ok(()) => match allocate(preferred) {
                Ok(capacity) => return settle(quota, capacity * width),
                Err(_) => {
                    quota.shrink_host_to(previous)?;
                }
            },
            Err(Error::BudgetExceeded { .. }) => {}
            Err(err) => return Err(err),
        }
    }
    quota.grow_measured(&[(Host, required)], Headroom::measure_host)?;
    match allocate(minimum) {
        Ok(capacity) => settle(quota, capacity * width),
        Err(err) => {
            quota.shrink_host_to(previous)?;
            Err(Error::Runtime(format!(
                "workspace allocation failed: {err}"
            )))
        }
    }
}

fn settle(quota: &mut Reservation, actual: usize) -> Result<()> {
    let held = quota.held_bytes(Host);
    if actual < held {
        quota.shrink_host_to(actual)?;
    } else if actual > held {
        quota.grow_measured(&[(Host, actual - held)], Headroom::measure_host)?;
    }
    Ok(())
}
