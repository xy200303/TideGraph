//! Pluggable peer-to-peer [`Transport`] SPI (without artificial bandwidth throttling),
//! [`TrafficModel`] complexity declarations, [`TransportStats`] telemetry, and [`InProcTransport`].

use std::io::Cursor;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex};

use arrow_array::RecordBatch;
use arrow_ipc::reader::StreamReader as IpcStreamReader;
use arrow_ipc::writer::StreamWriter as IpcStreamWriter;
use serde::{Deserialize, Serialize};
use tg_core::{Error, Result};

/// Collective reduction operator across workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    /// Element-wise sum.
    Sum,
    /// Element-wise maximum.
    Max,
    /// Element-wise minimum.
    Min,
}

/// Documented per-round network traffic complexity model for a distributed path.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TrafficModel {
    /// Communication topology (e.g. `"p2p-sparse-boundary"`, `"scatter-gather-tiles"`).
    pub topology: &'static str,
    /// Asymptotic message count per superstep.
    pub messages_per_round: &'static str,
    /// Asymptotic byte volume per superstep.
    pub bytes_complexity: &'static str,
}

/// Declared traffic model for distributed programmable graph construction (`OP_BUILD_KERNEL_TILE`):
/// 1 tile request + 1 Top-$K$ tile response per worker ($P$ messages total, linear in feature table & output Top-$K$ edges).
pub const TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL: TrafficModel = TrafficModel {
    topology: "scatter-gather-tiles",
    messages_per_round: "P",
    bytes_complexity: "O(P * |NodeFeatureTable| + N * top_k)",
};

/// Declared traffic model for distributed programmable message passing (`OP_PROPAGATE_STEP`):
/// 1 sparse boundary state push + 1 owned state slice pull per worker per superstep ($P$ messages/round,
/// byte volume strictly linear in cut boundary vertices $|V_{\text{boundary}}| \cdot C$ + owned partition $(N/P) \cdot C$).
pub const TRAFFIC_MODEL_PROPAGATE_SPARSE_BOUNDARY: TrafficModel = TrafficModel {
    topology: "p2p-sparse-boundary",
    messages_per_round: "P",
    bytes_complexity: "O(|V_boundary| * C + N * C)",
};

/// Declared traffic model for 2-stage distributed hash/range edge shuffle (`OP_SHUFFLE_STAGE1` + `OP_SHUFFLE_FINALIZE`):
/// Stage 1 routes each unpartitioned edge once to its source owner and destination owner ($P$ messages);
/// Stage 2 sends outgoing weight sums strictly for sparse boundary `mirror_gids` ($O(|V_{\text{boundary}}|)$ bytes, zero full-$N$ broadcast).
pub const TRAFFIC_MODEL_TWO_STAGE_HASH_SHUFFLE: TrafficModel = TrafficModel {
    topology: "two-stage-owner-shuffle",
    messages_per_round: "P",
    bytes_complexity: "O(|E| + N + |V_boundary|)",
};

/// Declared traffic model for cross-shard local subgraph & `ContextSubgraph` frontier fan-out (`OP_SHARD_NEIGHBORS`):
/// Each expansion round contacts ONLY workers owning active frontier vertices (`<= P` messages/round, zero messages to idle shards),
/// with byte volume strictly linear in visited vertices and incident edges $O(|V_{\text{visited}}| + |E_{\text{visited}}|)$.
pub const TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT: TrafficModel = TrafficModel {
    topology: "active-owner-frontier-fanout",
    messages_per_round: "<= active_frontier_owners(P)",
    bytes_complexity: "O(|V_visited| + |E_visited|)",
};

/// Declared traffic model for multi-level coarsening distributed `Leiden` (`OP_LEIDEN_*`):
/// At level $\ell$, local modularity/CPM sweeps and intra-community connectivity refinement exchange $P$ messages
/// of size $O(N_\ell)$, followed by worker-pre-aggregated super-node contraction $N_{\ell+1} \ll N_\ell$ of size $O(|E_{\text{cut},\ell}|)$.
pub const TRAFFIC_MODEL_MULTILEVEL_LEIDEN: TrafficModel = TrafficModel {
    topology: "multilevel-coarsening-p2p",
    messages_per_round: "P",
    bytes_complexity: "O(N_level + |E_cut_level|)",
};

/// Cumulative unthrottled byte and message counters observed on a transport or cluster handle.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportStats {
    /// Total payload bytes transmitted.
    pub tx_bytes: u64,
    /// Total payload bytes received.
    pub rx_bytes: u64,
    /// Total point-to-point or collective messages transmitted.
    pub messages_sent: u64,
}

/// Pluggable peer-to-peer and collective communication contract for `tg-distributed`.
pub trait Transport: Send + Sync + 'static {
    /// Transport scheme name (`"inproc"`, `"tcp"`, etc.).
    fn scheme(&self) -> &'static str;

    /// Zero-based rank of this worker (`0 .. world_size`).
    fn rank(&self) -> usize;

    /// Total number of participating workers $P$.
    fn world_size(&self) -> usize;

    /// Declared communication complexity model.
    fn traffic_model(&self) -> TrafficModel;

    /// Current cumulative byte and message telemetry snapshot.
    fn stats(&self) -> TransportStats;

    /// Exchange sparse point-to-point byte payloads for superstep `step_tag`.
    /// Only pairs present in `outbound` (`(dst_rank, payload)`) transmit messages.
    fn exchange_bytes(
        &self,
        step_tag: u32,
        outbound: &[(usize, Vec<u8>)],
    ) -> Result<Vec<(usize, Vec<u8>)>>;

    /// Exchange Arrow [`RecordBatch`]es directly between peer workers using Arrow IPC framing.
    fn exchange_batches(
        &self,
        step_tag: u32,
        outbound: &[(usize, RecordBatch)],
    ) -> Result<Vec<(usize, RecordBatch)>> {
        let mut raw_out = Vec::with_capacity(outbound.len());
        for (dst, batch) in outbound {
            let mut buf = Vec::new();
            {
                let mut writer = IpcStreamWriter::try_new(&mut buf, batch.schema_ref())?;
                writer.write(batch)?;
                writer.finish()?;
            }
            raw_out.push((*dst, buf));
        }
        let raw_in = self.exchange_bytes(step_tag, &raw_out)?;
        let mut batches = Vec::with_capacity(raw_in.len());
        for (src, bytes) in raw_in {
            let mut reader = IpcStreamReader::try_new(Cursor::new(bytes), None)?;
            if let Some(batch_res) = reader.next() {
                batches.push((src, batch_res?));
            }
        }
        Ok(batches)
    }

    /// Collective reduction over `f64` slices across all workers.
    fn all_reduce_f64(&self, local: &[f64], op: ReduceOp) -> Result<Vec<f64>>;

    /// Synchronize all workers at a superstep barrier.
    fn barrier(&self) -> Result<()>;
}

type MailboxEntry = (u32, usize, Vec<u8>);

struct InProcHub {
    world_size: usize,
    barrier: Barrier,
    mailboxes: Vec<Mutex<Vec<MailboxEntry>>>,
    reduce_slots: Mutex<Vec<Vec<f64>>>,
}

/// Zero-network in-process multi-thread mesh transport for local parallel execution and CI parity tests.
pub struct InProcTransport {
    rank: usize,
    hub: Arc<InProcHub>,
    tx_bytes: AtomicU64,
    rx_bytes: AtomicU64,
    messages_sent: AtomicU64,
}

impl InProcTransport {
    /// Create a connected mesh of `world_size` virtual workers sharing in-memory mailboxes.
    pub fn create_mesh(world_size: usize) -> Result<Vec<Arc<Self>>> {
        if world_size == 0 {
            return Err(Error::InvalidArgument(
                "world_size must be >= 1 for InProcTransport".into(),
            ));
        }
        let mut mailboxes = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            mailboxes.push(Mutex::new(Vec::new()));
        }
        let hub = Arc::new(InProcHub {
            world_size,
            barrier: Barrier::new(world_size),
            mailboxes,
            reduce_slots: Mutex::new(vec![Vec::new(); world_size]),
        });

        let mut peers = Vec::with_capacity(world_size);
        for rank in 0..world_size {
            peers.push(Arc::new(Self {
                rank,
                hub: Arc::clone(&hub),
                tx_bytes: AtomicU64::new(0),
                rx_bytes: AtomicU64::new(0),
                messages_sent: AtomicU64::new(0),
            }));
        }
        Ok(peers)
    }
}

impl Transport for InProcTransport {
    fn scheme(&self) -> &'static str {
        "inproc"
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.hub.world_size
    }

    fn traffic_model(&self) -> TrafficModel {
        TrafficModel {
            topology: "p2p-sparse-boundary",
            messages_per_round: "<= active_adjacent_partition_pairs(P)",
            bytes_complexity: "O(|V_outer|)",
        }
    }

    fn stats(&self) -> TransportStats {
        TransportStats {
            tx_bytes: self.tx_bytes.load(Ordering::Relaxed),
            rx_bytes: self.rx_bytes.load(Ordering::Relaxed),
            messages_sent: self.messages_sent.load(Ordering::Relaxed),
        }
    }

    fn exchange_bytes(
        &self,
        step_tag: u32,
        outbound: &[(usize, Vec<u8>)],
    ) -> Result<Vec<(usize, Vec<u8>)>> {
        for (dst, payload) in outbound {
            if *dst >= self.hub.world_size {
                return Err(Error::InvalidArgument(format!(
                    "dst_rank {} >= world_size {}",
                    dst, self.hub.world_size
                )));
            }
            self.tx_bytes
                .fetch_add(payload.len() as u64, Ordering::Relaxed);
            self.messages_sent.fetch_add(1, Ordering::Relaxed);
            let mut box_guard = self.hub.mailboxes[*dst]
                .lock()
                .map_err(|_| Error::Internal("poisoned InProc mailbox".into()))?;
            box_guard.push((step_tag, self.rank, payload.clone()));
        }

        self.hub.barrier.wait();

        let mut my_box = self.hub.mailboxes[self.rank]
            .lock()
            .map_err(|_| Error::Internal("poisoned InProc mailbox".into()))?;
        let mut received = Vec::new();
        let mut remaining = Vec::new();
        for (tag, src, data) in my_box.drain(..) {
            if tag == step_tag {
                self.rx_bytes
                    .fetch_add(data.len() as u64, Ordering::Relaxed);
                received.push((src, data));
            } else {
                remaining.push((tag, src, data));
            }
        }
        *my_box = remaining;
        drop(my_box);

        self.hub.barrier.wait();
        received.sort_unstable_by_key(|(src, _)| *src);
        Ok(received)
    }

    fn all_reduce_f64(&self, local: &[f64], op: ReduceOp) -> Result<Vec<f64>> {
        {
            let mut slots = self
                .hub
                .reduce_slots
                .lock()
                .map_err(|_| Error::Internal("poisoned InProc reduce lock".into()))?;
            slots[self.rank] = local.to_vec();
        }
        self.tx_bytes
            .fetch_add((local.len() * 8) as u64, Ordering::Relaxed);
        self.messages_sent.fetch_add(1, Ordering::Relaxed);

        self.hub.barrier.wait();

        let out = {
            let slots = self
                .hub
                .reduce_slots
                .lock()
                .map_err(|_| Error::Internal("poisoned InProc reduce lock".into()))?;
            let len = local.len();
            let mut acc = vec![
                match op {
                    ReduceOp::Sum => 0.0_f64,
                    ReduceOp::Max => f64::NEG_INFINITY,
                    ReduceOp::Min => f64::INFINITY,
                };
                len
            ];
            for worker_vec in slots.iter() {
                if worker_vec.len() != len {
                    return Err(Error::InvalidArgument(
                        "mismatched slice length in all_reduce_f64".into(),
                    ));
                }
                for i in 0..len {
                    acc[i] = match op {
                        ReduceOp::Sum => acc[i] + worker_vec[i],
                        ReduceOp::Max => acc[i].max(worker_vec[i]),
                        ReduceOp::Min => acc[i].min(worker_vec[i]),
                    };
                }
            }
            acc
        };
        self.rx_bytes
            .fetch_add((local.len() * 8) as u64, Ordering::Relaxed);

        self.hub.barrier.wait();
        Ok(out)
    }

    fn barrier(&self) -> Result<()> {
        self.hub.barrier.wait();
        Ok(())
    }
}
