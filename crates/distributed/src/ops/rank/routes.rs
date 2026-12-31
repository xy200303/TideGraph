//! Derive both ends of each gather list independently. Global IDs are sorted
//! once at installation, so CSR, GraphAr and shuffled edge order can differ.
use std::collections::{BTreeMap, HashSet};
use std::net::SocketAddr;
#[cfg(feature = "flight")]
use std::sync::{LazyLock, Mutex};
use tg_core::{Result, artifact::Fingerprint};

use super::invalid;
use crate::GraphPartitionShard;

/// A controller cannot redirect a worker or its join token to an arbitrary
/// endpoint. Administrators supply the exact trusted peer addresses. Embedded
/// loopback listeners are registered only for their lifetime in this process.
pub(crate) struct PeerSet {
    configured: Option<HashSet<String>>,
}

#[cfg(feature = "flight")]
static LOCAL: LazyLock<Mutex<HashSet<SocketAddr>>> = LazyLock::new(Mutex::default);

impl PeerSet {
    pub(crate) fn configured() -> Self {
        let addresses = std::env::var("TIDEGRAPH_WORKER_PEERS").unwrap_or_default();
        Self {
            configured: addresses
                .split(',')
                .filter(|x| !x.trim().is_empty())
                .map(|s| crate::normalize_peer_addr(s).map(str::to_owned))
                .collect::<Result<HashSet<_>>>()
                .ok(),
        }
    }

    #[cfg(feature = "flight")]
    pub(crate) fn listen(addr: SocketAddr, live: bool) {
        if addr.ip().is_loopback()
            && let Ok(mut local) = LOCAL.lock()
        {
            if live {
                local.insert(addr);
            } else {
                local.remove(&addr);
            }
        }
    }

    pub(super) fn check(&self, addr: &str) -> Result<()> {
        let remote: SocketAddr = addr
            .parse()
            .map_err(|_| invalid("peer must be an IP address and port"))?;
        if remote.port() == 0 || remote.ip().is_unspecified() {
            return Err(invalid("unroutable worker peer"));
        }
        let configured = self
            .configured
            .as_ref()
            .ok_or_else(|| invalid("invalid TIDEGRAPH_WORKER_PEERS configuration"))?;
        if configured.contains(addr) {
            return Ok(());
        }
        #[cfg(feature = "flight")]
        if configured.is_empty() && LOCAL.lock().is_ok_and(|local| local.contains(&remote)) {
            return Ok(());
        }
        Err(invalid(
            "pull target is not an authorized TIDEGRAPH_WORKER_PEERS endpoint",
        ))
    }
}

pub(crate) struct Incoming {
    pub owner: usize,
    pub slots: tg_core::ResultBuffer<u32>,
    pub digest: String,
}

pub(crate) struct Outgoing {
    pub indices: tg_core::ResultBuffer<u32>,
    pub digest: String,
}

pub(crate) struct Routes {
    pub incoming: Vec<Incoming>,
    pub outgoing: BTreeMap<usize, Outgoing>,
}

fn digest(source: usize, target: usize, ids: impl Iterator<Item = usize>) -> String {
    let mut h = Fingerprint::new("tg/pull-slots/v1");
    h.number(source as u64);
    h.number(target as u64);
    for id in ids {
        h.number(id as u64);
    }
    h.finish()
}

impl Routes {
    pub(super) fn validate(s: &GraphPartitionShard) -> Result<()> {
        if s.global_num_nodes == 0 {
            return Err(invalid("empty pull domain"));
        }
        s.validate_shape()?;
        Ok(())
    }

    pub(super) fn new(s: &GraphPartitionShard) -> Result<Self> {
        Self::validate(s)?;
        Self::derive(
            s,
            &s.mirror_gids,
            s.out_indptr
                .windows(2)
                .map(|p| p[0] as usize..p[1] as usize),
            &s.out_indices,
            |id| id,
        )
    }

    // For h = A * a the subscriptions are outgoing destinations. Deduce
    // exactly which owned authorities are needed remotely from the CSC.
    pub(super) fn forward(s: &GraphPartitionShard, destinations: &[u32]) -> Result<Self> {
        Self::derive(
            s,
            destinations,
            s.in_indptr.windows(2).map(|p| p[0] as usize..p[1] as usize),
            &s.in_local_or_mirror_srcs,
            |slot| {
                let i = slot as usize;
                if i < s.num_local_nodes {
                    (s.start_node + i) as u32
                } else {
                    s.mirror_gids[i - s.num_local_nodes]
                }
            },
        )
    }

    /// Both sides independently derive the same ordered source IDs.
    /// Symmetric rows already contain compact slots into [owned | mirrors].
    pub(crate) fn propagation(
        s: &GraphPartitionShard,
        direction: tg_backend::PropagateDirection,
        mirrors: &[u32],
        indptr: &[i64],
        indices: &[u32],
    ) -> Result<Self> {
        use tg_backend::PropagateDirection::*;
        match direction {
            OutToIn => Self::new(s),
            InToOut => Self::forward(s, mirrors),
            Undirected => Self::derive(
                s,
                mirrors,
                indptr.windows(2).map(|p| p[0] as usize..p[1] as usize),
                indices,
                |slot| {
                    let i = slot as usize;
                    if i < s.num_local_nodes {
                        (s.start_node + i) as u32
                    } else {
                        mirrors[i - s.num_local_nodes]
                    }
                },
            ),
        }
    }

    // Reverse the HITS gather direction. At both ends the digest covers
    // exactly the remote destinations reachable from this sender. Receiver
    // slots are local target IDs in ascending order, derived from its CSC.
    pub(crate) fn paths(s: &GraphPartitionShard, targets: &[u32]) -> Result<Self> {
        let transpose = Self::forward(s, targets)?;
        Ok(Self {
            incoming: transpose
                .outgoing
                .into_iter()
                .map(|(owner, route)| Incoming {
                    owner,
                    slots: route.indices,
                    digest: route.digest,
                })
                .collect(),
            outgoing: transpose
                .incoming
                .into_iter()
                .map(|route| {
                    (
                        route.owner,
                        Outgoing {
                            indices: route.slots,
                            digest: route.digest,
                        },
                    )
                })
                .collect(),
        })
    }

    pub(crate) fn symmetric(
        s: &GraphPartitionShard,
        mirrors: &[u32],
        indptr: &[usize],
        indices: &[u32],
    ) -> Result<Self> {
        Self::derive(
            s,
            mirrors,
            indptr.windows(2).map(|p| p[0]..p[1]),
            indices,
            |id| id,
        )
    }

    fn derive(
        s: &GraphPartitionShard,
        mirrors: &[u32],
        rows: impl Iterator<Item = std::ops::Range<usize>>,
        indices: &[u32],
        global_id: impl Fn(u32) -> u32,
    ) -> Result<Self> {
        let n = s.global_num_nodes;
        let width = n.div_ceil(s.world_size);
        let ws = tg_core::Workspace::local();
        let mut requests = BTreeMap::new();
        for (slot, &gid) in mirrors.iter().enumerate() {
            let source = gid as usize / width;
            if gid as usize >= n || source == s.rank {
                return Err(invalid("invalid remote mirror ID"));
            }
            route_rows(&mut requests, source, &ws)?.push(slot as u32)?;
        }
        let mut incoming = Vec::with_capacity(requests.len());
        for (owner, mut slots) in requests {
            let gid = |slot: u32| mirrors[slot as usize];
            slots.sort_unstable_by_key(|&slot| gid(slot));
            if slots.windows(2).any(|pair| gid(pair[0]) == gid(pair[1])) {
                return Err(invalid("duplicate mirror ID"));
            }
            let digest = digest(owner, s.rank, slots.iter().map(|&slot| gid(slot) as usize));
            incoming.push(Incoming {
                owner,
                slots: slots.into_result()?,
                digest,
            });
        }

        let mut sends = BTreeMap::new();
        for (local, row) in rows.enumerate() {
            for &raw in &indices[row] {
                let target = global_id(raw);
                if target as usize >= n {
                    return Err(invalid("invalid outgoing destination"));
                }
                let dest = target as usize / width;
                if dest != s.rank {
                    let rows = route_rows(&mut sends, dest, &ws)?;
                    if rows.last() != Some(&(local as u32)) {
                        rows.push(local as u32)?;
                    }
                }
            }
        }
        let mut outgoing = BTreeMap::new();
        for (dest, indices) in sends {
            let digest = digest(
                s.rank,
                dest,
                indices.iter().map(|&i| s.start_node + i as usize),
            );
            outgoing.insert(
                dest,
                Outgoing {
                    indices: indices.into_result()?,
                    digest,
                },
            );
        }
        Ok(Self { incoming, outgoing })
    }
}

fn route_rows<'a>(
    routes: &'a mut BTreeMap<usize, tg_core::WorkspaceBuffer<u32>>,
    rank: usize,
    ws: &tg_core::Workspace,
) -> Result<&'a mut tg_core::WorkspaceBuffer<u32>> {
    use std::collections::btree_map::Entry;
    Ok(match routes.entry(rank) {
        Entry::Occupied(slot) => slot.into_mut(),
        Entry::Vacant(slot) => slot.insert(ws.buffer()?),
    })
}
