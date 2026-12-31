//! Install a direction once. The owner order in the pool never depends on
//! response timing. No score lock is held across Flight calls.
use super::{
    Action, Column, Control, Kind, PeerSet, PullStats, VERSION, batch, invalid, routes::Routes,
};
use crate::{
    cluster::fanout_peers,
    protocol::{OP_PULL_CONTROL, PeerConnectionPool},
};
use arrow_array::Float32Array;
use bytes::Bytes;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use tg_core::Result;

pub(crate) struct Exchange {
    pub routes: Routes,
    pub(crate) pool: Option<PeerConnectionPool>,
    pub slots: usize,
    // Descending by length. Shorter subscriptions drop off the end as
    // pages complete. Connection indices stay fixed for the whole job.
    order: Vec<usize>,
}

impl Exchange {
    pub fn new(
        peers: &PeerSet,
        token: Option<&str>,
        routes: Routes,
        owners: Vec<(usize, String)>,
    ) -> Result<Self> {
        if owners.len() != routes.incoming.len() {
            return Err(invalid("missing owner route"));
        }
        let mut endpoints = Vec::with_capacity(owners.len());
        for ((owner, address), incoming) in owners.into_iter().zip(&routes.incoming) {
            if owner != incoming.owner {
                return Err(invalid("wrong owner order"));
            }
            peers.check(&address)?;
            endpoints.push(address);
        }
        let pool = if endpoints.is_empty() {
            None
        } else {
            Some(PeerConnectionPool::new(
                endpoints,
                token.map(str::to_owned),
            )?)
        };
        Ok(Self::from_routes(routes, pool))
    }

    pub(crate) fn from_routes(routes: Routes, pool: Option<PeerConnectionPool>) -> Self {
        let slots = routes.incoming.iter().map(|route| route.slots.len()).sum();
        let mut order: Vec<_> = (0..routes.incoming.len()).collect();
        order.sort_unstable_by_key(|&i| std::cmp::Reverse(routes.incoming[i].slots.len()));
        Self {
            order,
            routes,
            pool,
            slots,
        }
    }

    // At most one page per active owner in a group. Scatter immediately
    // and drop the Arrow buffers before starting another group.
    pub fn fetch(
        &self,
        job: u64,
        rank: usize,
        round: u32,
        mirrors: &mut tg_core::WorkspaceBuffer<f32>,
    ) -> Result<PullStats> {
        mirrors.resize(self.slots, 0.)?;
        let Some(pool) = &self.pool else {
            return Ok(PullStats::default());
        };
        let tx = AtomicU64::new(0);
        let rx = AtomicU64::new(0);
        let requests = AtomicU64::new(0);
        let batches = self.fill_pages(mirrors, |peer, page, rows| {
            let route = &self.routes.incoming[peer];
            let kind = Kind::Boundary {
                destination: rank,
                slots: route.digest.clone(),
                page,
            };
            let expected = Column {
                version: VERSION,
                job,
                round: round - 1,
                rank: route.owner,
                kind: kind.clone(),
            };
            let req = Control {
                version: VERSION,
                rank: route.owner,
                round: round - 1,
                action: Action::Read(kind),
            };
            let response = pool.call(
                peer,
                OP_PULL_CONTROL,
                job,
                Bytes::from(serde_json::to_vec(&req)?),
                &tx,
                &rx,
                &requests,
            )?;
            batch::receive(response, &expected, rows)
        })?;
        Ok(PullStats {
            boundary_batches: batches,
            boundary_value_bytes: self.slots as u64 * 4,
            peer_requests: requests.load(Relaxed),
            peer_tx_bytes: tx.load(Relaxed),
            peer_rx_bytes: rx.load(Relaxed),
            ..PullStats::default()
        })
    }

    fn fill_pages(
        &self,
        mirrors: &mut [f32],
        read: impl Fn(usize, usize, usize) -> Result<Float32Array> + Sync,
    ) -> Result<u64> {
        self.pages(read, |slots, values| {
            for (&slot, &score) in slots.iter().zip(values.values().iter()) {
                mirrors[slot as usize] = score;
            }
            Ok(())
        })
    }

    pub(crate) fn pages<T: Send>(
        &self,
        read: impl Fn(usize, usize, usize) -> Result<T> + Sync,
        mut consume: impl FnMut(&[u32], T) -> Result<()>,
    ) -> Result<u64> {
        self.pages_scaled(1, read, |slots, range, values| {
            consume(&slots[range], values)
        })
    }

    /// Split the flattened channel values, even if a single row spans
    /// multiple pages. Existing scalar exchanges pass a width of one.
    pub(crate) fn pages_scaled<T: Send>(
        &self,
        channels: usize,
        read: impl Fn(usize, usize, usize) -> Result<T> + Sync,
        mut consume: impl FnMut(&[u32], std::ops::Range<usize>, T) -> Result<()>,
    ) -> Result<u64> {
        if channels == 0 || self.slots.checked_mul(channels).is_none() {
            return Err(invalid("invalid exchange width"));
        }
        let routes = &self.routes.incoming;
        let mut active = self.order.as_slice();
        let mut page = 0;
        let mut batches = 0;
        while !active.is_empty() {
            // In-process partitions already execute on Rayon. A local read
            // never needs a new OS thread, or a second outstanding page.
            let width = if self.pool.is_some() { 8 } else { 1 };
            for owners in active.chunks(width) {
                let responses = fanout_peers(owners.len(), |index| {
                    let peer = owners[index];
                    let slots = &routes[peer].slots;
                    let range = batch::page_range(slots.len() * channels, page)?;
                    let values = read(peer, page, range.len())?;
                    Ok((slots.as_slice(), range, values))
                })?;
                batches += responses.len() as u64;
                for (slots, range, values) in responses {
                    consume(slots, range, values)?;
                }
            }
            page += 1;
            while active.last().is_some_and(|&peer| {
                page >= (routes[peer].slots.len() * channels).div_ceil(batch::PAGE_ROWS)
            }) {
                active = &active[..active.len() - 1];
            }
        }
        Ok(batches)
    }
}

#[cfg(test)]
#[test]
fn interrupted_tail_does_not_commit_or_skip_filled_slots_on_retry() -> Result<()> {
    use super::routes::Incoming;

    let rows = batch::PAGE_ROWS + 1;
    let exchange = Exchange {
        routes: Routes {
            incoming: vec![Incoming {
                owner: 0,
                slots: tg_core::Workspace::local()
                    .collect((0..rows as u32).rev())?
                    .into_result()?,
                digest: String::new(),
            }],
            outgoing: Default::default(),
        },
        pool: None,
        slots: rows,
        order: vec![0],
    };
    let mut scratch = vec![0.; rows];
    let result = exchange.fill_pages(&mut scratch, |_, page, count| {
        if page == 1 {
            return Err(invalid("injected tail failure"));
        }
        Ok(Float32Array::from(vec![1.; count]))
    });
    assert!(result.is_err());
    assert_eq!(scratch[0], 0.);
    assert!(scratch[1..].iter().all(|&x| x == 1.));
    let pages = exchange.fill_pages(&mut scratch, |_, page, count| {
        Ok(Float32Array::from(vec![2. + page as f32; count]))
    })?;
    assert_eq!(pages, 2);
    assert_eq!(scratch[0], 3.);
    assert!(scratch[1..].iter().all(|&x| x == 2.));
    Ok(())
}
