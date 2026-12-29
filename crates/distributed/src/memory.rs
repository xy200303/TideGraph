//! Use the same measured host headroom for shards, transport and solver state.
use tg_core::{Headroom, Reservation, Resource, Result, process_budget};

pub(crate) fn reserve(bytes: usize) -> Result<Reservation> {
    process_budget().reserve_measured(&[(Resource::Host, bytes)], Headroom::measure_host)
}

pub(crate) fn id_column(nodes: usize) -> Result<Vec<u32>> {
    let n = u32::try_from(nodes)
        .map_err(|_| tg_core::Error::InvalidArgument("node count exceeds u32".into()))?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(nodes)
        .map_err(|err| tg_core::Error::Runtime(err.to_string()))?;
    values.extend(0..n);
    Ok(values)
}
