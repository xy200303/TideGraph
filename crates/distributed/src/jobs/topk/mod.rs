//! Encode one input page once; concurrent sends borrow the same allocation.
//! For resident output a worker owns tiles r, r + P, ... . The CSR is filled in
//! source order with at most eight results in flight. Shared GraphAr output
//! uses one contiguous range per worker, returning one receipt and no edges.
use crate::cluster::{ClusterMode, DistributedClusterPlugin};
use crate::coordinator::{RemoteJobGuard, fanout_peers, next_job_id};
use crate::{
    memory::reserve,
    ops::topk::{
        Completion, Plan, Start, Task, VERSION, advance, capacity, invalid,
        ipc::{self, Data},
        page_id,
    },
    protocol::{
        OP_TOP_K_INSTALL, OP_TOP_K_RUN, OP_TOP_K_START, OP_TOP_K_WRITE, Payload, PeerConnectionPool,
    },
};
use bytes::Bytes;
use std::path::Path;
use tg_backend::{TopKInput, TopKRequest};
use tg_core::{CancellationToken, CsrGraph, Error, Result, SharedOutput, StreamingGraphArWriter};
use tg_model::FeatureView;

#[cfg(all(test, feature = "flight"))]
mod recovery;

struct Build<'a> {
    cluster: &'a DistributedClusterPlugin,
    peers: &'a PeerConnectionPool,
    plan: Plan,
    cancel: &'a CancellationToken,
}

fn message(value: &impl serde::Serialize) -> Result<Payload> {
    Payload::admit(serde_json::to_vec(value)?.into())
}

impl Build<'_> {
    fn call(&self, rank: usize, op: u32, payload: Payload) -> Result<Bytes> {
        self.cancel.check()?;
        let cluster = self.cluster;
        self.peers.call_prepared(
            rank,
            op,
            self.plan.job,
            payload,
            &cluster.tx_bytes,
            &cluster.rx_bytes,
            &cluster.messages_sent,
        )
    }

    fn all(
        &self,
        op: u32,
        expected: &str,
        body: impl Fn(usize) -> Result<Payload> + Sync,
    ) -> Result<()> {
        for start in (0..self.plan.workers).step_by(8) {
            fanout_peers((self.plan.workers - start).min(8), |i| {
                let rank = start + i;
                let response = self.call(rank, op, body(rank)?)?;
                if response.as_ref() != expected.as_bytes() {
                    return Err(invalid("worker acknowledged a different snapshot"));
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn send(&self, snapshot: &mut String, seq: usize, data: Data) -> Result<()> {
        let payload = ipc::encode(self.plan.job, seq, data)?;
        let bytes = payload.clone().into_bytes();
        let next = advance(snapshot, &page_id(&bytes));
        self.all(OP_TOP_K_INSTALL, &next, |_| Ok(payload.clone()))?;
        *snapshot = next;
        let mut stats = self
            .cluster
            .top_k_stats
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let copies = self.plan.workers as u64;
        stats.installed_bytes += bytes.len() as u64 * copies;
        if seq < self.plan.dictionary() {
            stats.dictionary_pages += copies;
        } else {
            stats.candidate_pages += copies;
        }
        Ok(())
    }

    fn install(&self, input: TopKInput<'_>, output: Option<SharedOutput>) -> Result<String> {
        let plan = self.plan;
        let mut snapshot = plan.identity()?;
        self.all(OP_TOP_K_START, &snapshot, |rank| {
            message(&Start {
                plan,
                rank,
                output: output.clone(),
            })
        })?;
        if let TopKInput::Features { view, .. } = input {
            for (seq, weights) in view
                .idf_weights()
                .chunks(crate::ops::topk::PAGE_ROWS)
                .enumerate()
            {
                let _quota = reserve(size_of_val(weights))?;
                self.send(&mut snapshot, seq, Data::Dictionary(weights.to_vec()))?;
            }
        }
        let read_bytes = match input {
            TopKInput::Features {
                view: FeatureView::DiskSharded(catalog),
                ..
            } => catalog.tile_read_bound(plan.page_nodes)?.saturating_mul(6),
            _ => 0,
        };
        for index in 0..plan.pages() {
            self.cancel.check()?;
            let rows = plan.page(index)?;
            let page_bytes = match input {
                TopKInput::Features {
                    view: FeatureView::InMemory(data),
                    ..
                } => {
                    let len = data.indptr[rows.end]
                        .checked_sub(data.indptr[rows.start])
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| invalid("bad source range"))?;
                    len.saturating_mul(4).saturating_add(rows.len() * 16 + 8)
                }
                TopKInput::Features { .. } => read_bytes,
                TopKInput::Vectors { .. } => rows
                    .len()
                    .saturating_mul(plan.width.saturating_mul(4).saturating_add(5)),
            };
            let _quota = reserve(page_bytes)?;
            let page = match input {
                TopKInput::Features { view, .. } => {
                    let data = view.slice_tile(rows.start, rows.len())?;
                    if data.num_nodes != rows.len()
                        || data.start_node_id as usize != rows.start
                        || data.num_entities != plan.width
                    {
                        return Err(invalid("feature range changed during upload"));
                    }
                    Data::Features(data)
                }
                TopKInput::Vectors { vectors, .. } => {
                    Data::Vectors(vectors.slice_tile(rows.start, rows.len())?)
                }
            };
            self.send(&mut snapshot, plan.dictionary() + index, page)?;
        }
        Ok(snapshot)
    }

    fn write(
        &self,
        rank: usize,
        snapshot: &str,
        writer: &StreamingGraphArWriter,
    ) -> Result<tg_backend::TopKReceipt> {
        let plan = self.plan;
        let payload = message(&Task {
            version: VERSION,
            job: plan.job,
            index: rank,
            snapshot,
        })?;
        let sent = payload.clone().into_bytes().len();
        let reply = self.call(rank, OP_TOP_K_WRITE, payload)?;
        if reply.len() > 4096 {
            return Err(invalid("oversized partition receipt"));
        }
        let receipt: Completion = serde_json::from_slice(&reply)?;
        if receipt.snapshot != snapshot {
            return Err(invalid("wrong partition snapshot"));
        }
        self.cancel.check()?;
        let chunks = tg_backend::top_k_range(plan.tiles(), plan.workers, rank)?;
        let count = chunks.len();
        if receipt.checkpoint_hits > count {
            return Err(invalid("checkpoint hits exceed assigned tiles"));
        }
        let sealed = writer.bind_shared(receipt.partition, chunks, plan.top_k)?;
        let mut stats = self
            .cluster
            .top_k_stats
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        stats.anchor_tasks += (count - receipt.checkpoint_hits) as u64;
        stats.checkpoint_hits += receipt.checkpoint_hits as u64;
        stats.task_bytes += sent as u64;
        stats.partition_receipts += 1;
        stats.receipt_bytes += reply.len() as u64;
        Ok(tg_backend::TopKReceipt {
            partition: sealed,
            kernel: receipt.kernel,
            checkpoint_hits: receipt.checkpoint_hits,
        })
    }

    fn run(&self, index: usize, snapshot: &str) -> Result<CsrGraph> {
        let plan = self.plan;
        let payload = message(&Task {
            version: VERSION,
            job: plan.job,
            index,
            snapshot,
        })?;
        let sent = payload.clone().into_bytes().len();
        let reply = self.call(index % plan.workers, OP_TOP_K_RUN, payload)?;
        let bytes = reply.len();
        // Arrow may realign the body. The owned CSR also has a separate
        // degree array, including for large tiles with no retained edges.
        let align = reserve(
            bytes
                .saturating_mul(2)
                .saturating_add(plan.range(index)?.len() * 4)
                .saturating_add(65536),
        )?;
        let tile = ipc::result(plan, index, snapshot, reply)?.retain_import_quota(align)?;
        let mut stats = self
            .cluster
            .top_k_stats
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        stats.anchor_tasks += 1;
        stats.task_bytes += sent as u64;
        stats.result_pages += 1;
        stats.result_bytes += bytes as u64;
        Ok(tile)
    }
}

impl DistributedClusterPlugin {
    pub(crate) fn shared_output(&self) -> Result<(&PeerConnectionPool, &Path)> {
        match (&self.mode, &self.shared_root) {
            (ClusterMode::TcpPeers { pool }, Some(root)) => Ok((pool, root)),
            _ => Err(Error::BackendUnsupported {
                backend: self.name.clone(),
                algorithm: "stream_top_k".into(),
                reason: "Flight output requires an explicit shared root".into(),
            }),
        }
    }

    pub(crate) fn layout(
        &self,
        request: TopKRequest<'_>,
        destination: &Path,
    ) -> Result<tg_backend::TopKLayout> {
        let (pool, root) = self.shared_output()?;
        let parent = destination
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        if parent.canonicalize()? != root || destination.file_name().is_none() {
            return Err(invalid("output must be a direct child of the shared root"));
        }
        let plan = Plan::new(0, pool.len(), request)?;
        Ok(tg_backend::TopKLayout {
            tile_nodes: plan.tile_nodes,
            workers: plan.workers,
        })
    }

    pub(crate) fn remote_graphar(
        &self,
        request: TopKRequest<'_>,
        writer: &mut StreamingGraphArWriter,
        cancel: &CancellationToken,
    ) -> Result<Vec<tg_backend::TopKReceipt>> {
        let _ = crate::TRAFFIC_MODEL_REMOTE_TOP_K;
        let (pool, root) = self.shared_output()?;
        let plan = Plan::new(next_job_id(), pool.len(), request)?;
        cancel.check()?;
        if plan.nodes == 0 {
            return Ok(Vec::new());
        }
        let output = writer.share(root, plan.identity()?, request.shared_checkpoints, cancel)?;
        let build = Build {
            cluster: self,
            peers: pool,
            plan,
            cancel,
        };
        let _guard = RemoteJobGuard::new(self, pool, plan.job);
        let snapshot = build.install(request.input, Some(output))?;
        let mut receipts = capacity(plan.workers)?;
        for first in (0..plan.workers).step_by(8) {
            cancel.check()?;
            receipts.extend(fanout_peers((plan.workers - first).min(8), |i| {
                build.write(first + i, &snapshot, writer)
            })?);
        }
        Ok(receipts)
    }

    pub(crate) fn remote_top_k(
        &self,
        pool: &PeerConnectionPool,
        request: TopKRequest<'_>,
    ) -> Result<CsrGraph> {
        let _ = crate::TRAFFIC_MODEL_REMOTE_TOP_K;
        let plan = Plan::new(next_job_id(), pool.len(), request)?;
        if plan.nodes == 0 {
            return CsrGraph::new(0, vec![0], vec![], vec![]);
        }
        let edges = plan.nodes.saturating_mul(plan.top_k.min(plan.nodes - 1));
        let quota = reserve(
            edges
                .saturating_mul(8)
                .saturating_add(plan.nodes.saturating_mul(12))
                .saturating_add(8),
        )?;
        let build = Build {
            cluster: self,
            peers: pool,
            plan,
            cancel: &CancellationToken::default(),
        };
        let _guard = RemoteJobGuard::new(self, pool, plan.job);
        let snapshot = build.install(request.input, None)?;
        let mut indptr = capacity(plan.nodes + 1)?;
        let mut indices = capacity(edges)?;
        let mut weights = capacity(edges)?;
        indptr.push(0);
        let width = plan.workers.min(8);
        for first in (0..plan.tiles()).step_by(width) {
            let outputs = fanout_peers((plan.tiles() - first).min(width), |i| {
                build.run(first + i, &snapshot)
            })?;
            for tile in outputs {
                let base = indices.len() as i64;
                indptr.extend(tile.indptr[1..].iter().map(|&v| base + v));
                indices.extend(tile.indices);
                weights.extend(tile.weights);
            }
        }
        CsrGraph::new(plan.nodes, indptr, indices, weights)?.retain_import_quota(quota)
    }
}
