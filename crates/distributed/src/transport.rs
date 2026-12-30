//! Distributed operator traffic models and observed worker traffic.
use serde::{Deserialize, Serialize};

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

/// D directed dependencies, P workers, K bytes of encoded key or URI.
/// Metadata crosses Flight. Two source scans per worker are storage I/O,
/// including off-host object reads, and are measured separately.
pub const TRAFFIC_MODEL_SHARED_MOUNT: TrafficModel = TrafficModel {
    topology: "flight-verified-mount",
    messages_per_round: "P mount requests and P receipts per job, retries and cleanup separate",
    bytes_complexity: "O(P*(1+K)+D) Flight bytes for fixed-width rank IDs, two storage scans per worker",
};

/// A resident partition is installed once per job. M is the sum of
/// distinct remote source counts per destination, including repeated
/// sources across different destinations. Q sums pages of 65,536 values in each worker’s longest column.
pub const TRAFFIC_MODEL_PARTITION_INSTALL: TrafficModel = TrafficModel {
    topology: "flight-range-partition",
    messages_per_round: "2*Q request frames and Q acknowledgements per installation, retries separate",
    bytes_complexity: "20*N + 16*P + 20*E + 4*M value bytes plus IPC validity, padding and O(Q) headers",
};

/// B is the sum of distinct remote vertices per consumer after projecting
/// both directions. Q sums ceil(pair_slots/65536) per nonempty directed
/// peer pair. P workers are installed once. Retries are counted separately.
pub const TRAFFIC_MODEL_REMOTE_NEIGHBORS: TrafficModel = TrafficModel {
    topology: "flight-symmetric-pull",
    messages_per_round: "P step RPCs + Q peer pages, one extra such phase for LPA scoring",
    bytes_complexity: "4*B + O(P+Q) per phase, then paged results once (4*N K-core or 12*N LPA plus framing)",
};

/// A active (sender, owner) pairs, U distinct improving target slots
/// summed over these pairs, Q = sum ceil(pair_rows/65536). Every page
/// goes directly between workers. Control and results are separate.
pub const TRAFFIC_MODEL_REMOTE_PATHS: TrafficModel = TrafficModel {
    topology: "flight-active-targets",
    messages_per_round: "2*P control RPCs + Q worker page RPCs, retries separate",
    bytes_complexity: "4*U BFS or 8*U SSSP bytes + O(P+A+Q) control and framing, then 4*N final bytes once",
};

/// B distinct remote neighbors, R requested forward rows (including
/// continuations), F entries in these rows, I nonzero mirror increments.
/// F can exceed the number of cut edges. No global DAG crosses the coordinator.
pub const TRAFFIC_MODEL_REMOTE_TRIANGLES: TrafficModel = TrafficModel {
    topology: "flight-forward-row-pull",
    messages_per_round: "3*P phase RPCs once, degree and selected row pages per adjacent pair, owned and sparse increment result pages",
    bytes_complexity: "4*B + 8*R + 4*F peer bytes, 12*(N+I) result bytes, plus route setup and IPC framing",
};

/// Each incoming CSC slot is local to one partition. M counts distinct
/// (source vertex, destination rank) mirrors. Q sums max(1, ceil((owned +
/// mirrors)/65536)) over workers. Installation, retries and release are separate.
pub const TRAFFIC_MODEL_REMOTE_WCC: TrafficModel = TrafficModel {
    topology: "flight-local-forests",
    messages_per_round: "Q page requests and Q responses once per job, independent of diameter",
    bytes_complexity: "4*N owned leader bytes + 8*M mirror/leader bytes + O(Q) metadata and IPC framing",
};

/// B distinct slots across D directed pairs. Each pair with b slots needs
/// ceil(b/65536) requests. Q is their sum (D <= Q < D + B/65536 for D > 0).
/// S is the sum of max(1, ceil(owned_rows/65536)) across all owners.
/// PPR adds S one-time uploads. Each checkpoint saves S exports, reusing
/// the final result if due. Restore uses S private uploads and P commits.
/// Each phase carries 4*N value bytes plus O(S+P) envelopes and scalars.
pub const TRAFFIC_MODEL_REMOTE_PULL: TrafficModel = TrafficModel {
    topology: "flight-owner-pull",
    messages_per_round: "P step RPCs + Q peer pages (+ P normalizations for eigenvector)",
    bytes_complexity: "4*B value bytes + O(P+Q) per round; 4*N + O(S+P) per score transfer, retries separate",
};

/// Count pages separately by direction. Q_h and Q_a sum ceil(b/65536)
/// across nonempty source and destination routes respectively. Final
/// result pages carry 8*N value bytes in addition to iteration traffic.
pub const TRAFFIC_MODEL_REMOTE_HITS: TrafficModel = TrafficModel {
    topology: "flight-bidirectional-hits",
    messages_per_round: "Q_h + Q_a boundary pages + 2*P steps + 2*P normalizations",
    bytes_complexity: "4*(B_h+B_a) value bytes + O(P+Q_h+Q_a) envelopes and scalars, retries separate",
};

/// Shared Top-K borrows the source and publishes disjoint ranges. Each of P
/// workers returns one fixed-size receipt. File I/O and comparisons are local.
pub const TRAFFIC_MODEL_SHARED_TOP_K: TrafficModel = TrafficModel {
    topology: "inproc-source-ranges",
    messages_per_round: "0 network messages, P shared assignments and up to P receipts per job",
    bytes_complexity: "0 network bytes, O(P) control bytes, no edge payload to coordinator",
};

/// P active workers, A anchor tasks, C candidate pages and D dictionary pages.
/// F is encoded input size, R the encoded resident CSR. Every worker needs
/// all candidates for exact scoring. No per-anchor dictionary or feature
/// retransmission. The final release also contacts any inactive peers W-P.
/// A fresh job revalidates all P*F input bytes even on a full checkpoint
/// hit. Restored tiles stay on the worker, with one hit count per receipt.
pub const TRAFFIC_MODEL_REMOTE_TOP_K: TrafficModel = TrafficModel {
    topology: "flight-resident-candidates",
    messages_per_round: "P*(1+D+C) setup, A resident tasks or P shared writes, W releases, retries separate",
    bytes_complexity: "P*F + R + O(P*(D+C+1) + A + W), shared output omits R and A, filesystem I/O separate",
};

/// Declared traffic model for distributed programmable graph construction (`OP_BUILD_KERNEL_TILE`):
/// 1 tile request + 1 Top-$K$ tile response per worker ($P$ messages total, linear in feature table & output Top-$K$ edges).
pub const TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL: TrafficModel = TrafficModel {
    topology: "source owners with shared IPC or resident projected inputs",
    messages_per_round: "P requests and P replies, retries separate",
    bytes_complexity: "resident O(P * projected input + N * top_k), shared output O(P * rule size) Flight plus shared page reads",
};

/// B distinct remote rows summed over consumers. C channels, S selected
/// degree/sum columns. Q = sum ceil(b_ij*C/65536). Initial mirrors arrive
/// during installation, so the first step and local-only rules need no
/// peer requests. Final result pages are fetched once after termination.
pub const TRAFFIC_MODEL_PROPAGATE_SPARSE_BOUNDARY: TrafficModel = TrafficModel {
    topology: "flight-propagation-mirrors",
    messages_per_round: "P scalar RPCs plus Q peer pages for dependent rounds, 2P setup calls after installation",
    bytes_complexity: "setup 4*(N+B)*(C+S)+4*B plus features and metadata. 4*B*C per dependent round + O(P+Q) framing. Final 4*N*C bytes once",
};

/// K sums distinct feature counts per active partition, including duplicates
/// across partitions. Worst case K=P*D if every partition uses all D features.
pub const TRAFFIC_MODEL_REMOTE_BIPARTITE: TrafficModel = TrafficModel {
    topology: "flight-bipartite-subscribed-features",
    messages_per_round: "2P RPCs for P active owners. P setup calls and one final read per owner, plus availability probes and cleanup",
    bytes_complexity: "install O(E+N+K). Each round 8*K value bytes + O(P) control/IPC. Final 4*N bytes once",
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

/// Q owner batches of at most 128 roots. H additional pages for long rows.
/// Requests and replies cover active roots and the edges actually scanned.
pub const TRAFFIC_MODEL_SAMPLING: TrafficModel = TrafficModel {
    topology: "owner-directed paged neighborhood reads",
    messages_per_round: "Q + H requests and Q + H replies per sampling pass",
    bytes_complexity: "O(128*(Q+H) + traversed entries), no all-worker broadcast",
};
