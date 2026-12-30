//! Probe or release every peer even when one rejects the request. Keep the original
//! algorithm error and expose missing acknowledgements to the caller.
use crate::cluster::DistributedClusterPlugin;
use crate::protocol::{OP_RELEASE_JOB, PeerConnectionPool};
use bytes::Bytes;
use std::sync::atomic::Ordering;
use tg_core::{Error, Result};

// A control command has no worker barrier. Keep a bounded number of
// blocking waits outside Rayon and always inspect all answers in rank order.
// If spawning a helper fails, the caller still performs its assigned RPC.
pub(crate) fn controls(
    count: usize,
    call: impl Fn(usize) -> Result<()> + Sync,
) -> (Result<()>, u64) {
    const WIDTH: usize = 8;
    let mut failures = 0;
    let mut first = Ok(());
    let mut record = |result: Result<()>| {
        if result.is_err() {
            failures += 1;
            if first.is_ok() {
                first = result;
            }
        }
    };
    for start in (0..count).step_by(WIDTH) {
        let end = count.min(start + WIDTH);
        std::thread::scope(|scope| {
            let mut pending = Vec::with_capacity(end - start - 1);
            for rank in start + 1..end {
                let call = &call;
                pending.push((
                    rank,
                    std::thread::Builder::new().spawn_scoped(scope, move || call(rank)),
                ));
            }
            record(call(start));
            for (rank, handle) in pending {
                let result = match handle {
                    Ok(task) => task.join().unwrap_or_else(|_| {
                        Err(Error::Internal("worker control thread panicked".into()))
                    }),
                    Err(_) => call(rank),
                };
                record(result);
            }
        });
    }
    (first, failures)
}

pub(crate) struct RemoteJobGuard<'a> {
    cluster: &'a DistributedClusterPlugin,
    pool: &'a PeerConnectionPool,
    job_id: u64,
    armed: bool,
}

impl<'a> RemoteJobGuard<'a> {
    pub(crate) fn new(
        cluster: &'a DistributedClusterPlugin,
        pool: &'a PeerConnectionPool,
        job_id: u64,
    ) -> Self {
        Self {
            cluster,
            pool,
            job_id,
            armed: true,
        }
    }
    /// The long-lived owner releases the job on last drop.
    pub(crate) fn transfer(mut self) -> u64 {
        self.armed = false;
        self.job_id
    }
}

impl Drop for RemoteJobGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let cluster = self.cluster;
        let (_, failures) = controls(self.pool.len(), |idx| {
            let response = self.pool.call(
                idx,
                OP_RELEASE_JOB,
                self.job_id,
                Bytes::new(),
                &cluster.tx_bytes,
                &cluster.rx_bytes,
                &cluster.messages_sent,
            )?;
            if !response.is_empty() {
                return Err(Error::InvalidArgument(
                    "unexpected release acknowledgment".into(),
                ));
            }
            Ok(())
        });
        if failures != 0 {
            cluster
                .release_failures
                .fetch_add(failures, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
#[test]
fn controls_overlap_and_count_every_rejection_in_order() {
    use std::sync::{Mutex, atomic::AtomicUsize, mpsc};
    let visits = [const { AtomicUsize::new(0) }; 19];
    let (send, recv) = mpsc::sync_channel(1);
    let recv = Mutex::new(recv);
    let (result, failed) = controls(visits.len(), |rank| {
        visits[rank].fetch_add(1, Ordering::Relaxed);
        if rank == 0 {
            recv.lock()
                .map_err(|_| Error::Internal("control test lock".into()))?
                .recv_timeout(std::time::Duration::from_secs(3))
                .map_err(|_| Error::Runtime("probe waits were serialized".into()))?;
        } else if rank == 1 {
            assert!(send.send(()).is_ok());
        }
        if [0, 1, 8, 18].contains(&rank) {
            return Err(Error::Runtime(rank.to_string()));
        }
        Ok(())
    });
    assert_eq!(failed, 4);
    assert!(matches!(result,Err(Error::Runtime(msg)) if msg=="0"));
    assert!(visits.iter().all(|n| n.load(Ordering::Relaxed) == 1));
}
