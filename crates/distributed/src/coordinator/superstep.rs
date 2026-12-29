//! Coordinator job namespace counter, mirror-symmetry verifier, and scoped peer fan-out.

use crate::protocol::ShardMeta;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use tg_core::{Error, Result};

// Give independently started controllers distinct job namespaces. The worker
// maps are shared by all authenticated clients, not scoped to one connection.
pub(crate) fn next_job_id() -> u64 {
    use std::hash::{BuildHasher, RandomState};
    use std::sync::LazyLock;
    static IDS: LazyLock<RandomState> = LazyLock::new(RandomState::new);
    static SEQUENCE: AtomicU64 = AtomicU64::new(1);
    IDS.hash_one(SEQUENCE.fetch_add(1, Ordering::Relaxed))
}

// The shard summary lists incoming owners. Undirected projections also
// need the reverse subscriptions, even for a directed input graph.
pub(crate) fn symmetric_peers(
    metas: &[ShardMeta],
    job: u64,
    workers: usize,
    n: usize,
) -> Result<Vec<std::collections::BTreeSet<usize>>> {
    if metas.len() != workers {
        return Err(Error::InvalidArgument("wrong partition count".into()));
    }
    let mut adjacent = vec![std::collections::BTreeSet::new(); workers];
    for (rank, meta) in metas.iter().enumerate() {
        meta.check(job, rank, workers, n)?;
        for &owner in &meta.owners {
            adjacent[rank].insert(owner);
            adjacent[owner].insert(rank);
        }
    }
    Ok(adjacent)
}

/// Fan out blocking peer RPCs or barrier-synchronized in-process worker rounds across `count`
/// peers on scoped OS threads (`std::thread::scope`) rather than the global Rayon compute pool.
/// Keeping socket reads and multi-worker barriers off Rayon prevents thread-pool starvation when
/// in-process `WorkerServer` threads share the same global Rayon pool on `1..=4`-core machines.
pub(crate) fn fanout_peers<T, F>(count: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Sync,
{
    fanout_items(0..count, f)
}

pub(crate) fn fanout_items<I: Send, T: Send>(
    items: impl ExactSizeIterator<Item = I>,
    f: impl Fn(I) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let count = items.len();
    if count < 2 {
        return items.map(f).collect();
    }
    thread::scope(|s| {
        let f_ref = &f;
        let handles: Vec<_> = items.map(|item| s.spawn(move || f_ref(item))).collect();
        let mut out = Vec::with_capacity(count);
        for h in handles {
            let item = h
                .join()
                .map_err(|_| Error::Internal("distributed peer fanout thread panicked".into()))??;
            out.push(item);
        }
        Ok(out)
    })
}
