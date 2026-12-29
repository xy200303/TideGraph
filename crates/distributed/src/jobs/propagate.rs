//! Bind shared or Flight execution once. Statistics are always read
//! from the original graph, independent of the direction of propagation.
use crate::cluster::{ClusterMode, DistributedClusterPlugin};
use crate::coordinator::fanout_peers;
use crate::{
    PullStats,
    memory::reserve,
    ops::rank::{PAGE_ROWS, page_range},
    ops::{
        propagate::{
            ipc::{Inputs, Scope},
            transfer::{Action, Request},
        },
        propagate_shared, validate_distributed_propagate_spec,
    },
    protocol::{
        OP_INSTALL_PROPAGATE_JOB, OP_PROPAGATE_CONTROL, OP_PROPAGATE_LAYOUT, PeerConnectionPool,
    },
};
use bytes::Bytes;
use tg_backend::{PropagateResult, PropagateSpec, RuleInputs, symmetric::column};
use tg_core::{Error, Result};
use tg_model::{GraphStorageView, GraphView};

type DegreeColumns = (Vec<u32>, Vec<u32>, Vec<f32>);

fn degree_columns(g: &GraphView<'_>, needs: &RuleInputs<'_>) -> Result<DegreeColumns> {
    let n = g.num_nodes();
    let mut od = column(n * usize::from(needs.out_degree), 0u32)?;
    let mut id = column(n * usize::from(needs.in_degree), 0u32)?;
    let mut sums = column(n * usize::from(needs.out_weight_sum), 0f32)?;
    if od.is_empty() && id.is_empty() && sums.is_empty() {
        return Ok((od, id, sums));
    }
    let mut visit =
        |start: usize, indptr: &[i64], indices: &[u32], weights: &[f32]| -> Result<()> {
            if !od.is_empty() || !sums.is_empty() {
                for (i, row) in indptr.windows(2).enumerate() {
                    let range = row[0] as usize..row[1] as usize;
                    if !od.is_empty() {
                        od[start + i] = u32::try_from(range.len()).map_err(|_| {
                            Error::InvalidArgument("propagation out-degree exceeds u32".into())
                        })?;
                    }
                    if !sums.is_empty() {
                        sums[start + i] = weights[range].iter().fold(0., |sum, &w| sum + w);
                    }
                }
            }
            if !id.is_empty() {
                for &target in indices {
                    let degree = &mut id[target as usize];
                    *degree = degree.checked_add(1).ok_or_else(|| {
                        Error::InvalidArgument("propagation in-degree exceeds u32".into())
                    })?;
                }
            }
            Ok(())
        };
    match g.storage {
        GraphStorageView::InMemory(frag) => {
            let csr = &frag.csr;
            visit(0, &csr.indptr, &csr.indices, &csr.weights)?;
        }
        GraphStorageView::DiskScanned(cat) => cat.stream_chunks_ping_pong(|chunk| {
            visit(
                chunk.start_node,
                &chunk.indptr,
                &chunk.indices,
                &chunk.weights,
            )
        })?,
    }
    Ok((od, id, sums))
}

impl DistributedClusterPlugin {
    pub(crate) fn run_propagation(
        &self,
        g: &GraphView<'_>,
        spec: &PropagateSpec,
    ) -> Result<PropagateResult> {
        validate_distributed_propagate_spec(&self.name, spec)?;
        let n = g.num_nodes();
        let needs = spec.inputs(n, false)?;
        if let Some(table) = &spec.node_features {
            table.validate_columns()?;
        }
        if n == 0 {
            return Ok(PropagateResult {
                states: Vec::new(),
                channels: spec.channels,
                iterations: 0,
                residual_l1: 0.,
            });
        }
        let stats = usize::from(needs.out_degree)
            + usize::from(needs.in_degree)
            + usize::from(needs.out_weight_sum);
        let words = n
            .checked_mul(stats)
            .ok_or_else(|| Error::InvalidArgument("propagation statistics size".into()))?;
        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let slots = spec
                    .init_state
                    .len()
                    .checked_mul(2)
                    .and_then(|s| s.checked_add(words))
                    .ok_or_else(|| {
                        Error::InvalidArgument("propagation workspace overflow".into())
                    })?;
                let _workspace = g.resource_budget().reserve_output::<u32>(slots)?;
                let (od, id, sums) = degree_columns(g, &needs)?;
                let shards = self.build_inproc_shards(g)?;
                propagate_shared(local_engine, &shards, spec, od, id, sums)
            }
            ClusterMode::TcpPeers { pool } => self.propagate_flight(g, pool, spec, words, &needs),
        }
    }

    fn propagate_flight(
        &self,
        g: &GraphView<'_>,
        pool: &PeerConnectionPool,
        spec: &PropagateSpec,
        words: usize,
        needs: &RuleInputs<'_>,
    ) -> Result<PropagateResult> {
        let channels = spec.channels;
        let n = g.num_nodes();
        let world = pool.len();
        let (job, _guard, metas) = self.install_tcp_shards(pool, g)?;
        let scope =
            |rank: usize| Scope::new(job, rank, spec, n, world, metas[rank].snapshot.clone());
        // The coordinator releases all projected columns and mirror IDs
        // before the first step. Only per-rank counts survive installation.
        let boundaries = {
            let _columns = g.resource_budget().reserve_output::<u32>(words)?;
            let (od, id, sums) = degree_columns(g, needs)?;
            let inputs = Inputs {
                spec,
                out_degrees: &od,
                in_degrees: &id,
                sums: &sums,
            };
            fanout_peers(world, |rank| {
                let meta = &metas[rank];
                meta.check(job, rank, world, n)?;
                if meta.snapshot != metas[0].snapshot {
                    return Err(Error::InvalidArgument(
                        "propagation snapshot mismatch".into(),
                    ));
                }
                let scope = scope(rank);
                let receipt = pool.call(
                    rank,
                    OP_PROPAGATE_LAYOUT,
                    job,
                    Bytes::from(serde_json::to_vec(&scope)?),
                    &self.tx_bytes,
                    &self.rx_bytes,
                    &self.messages_sent,
                )?;
                let mirrors = scope.mirrors(receipt, meta.start_node, meta.num_local_nodes, n)?;
                let input = inputs.encode(
                    scope,
                    meta.start_node,
                    meta.num_local_nodes,
                    &mirrors.ids,
                    pool.peers(),
                )?;
                let reply = pool.call_prepared(
                    rank,
                    OP_INSTALL_PROPAGATE_JOB,
                    job,
                    input,
                    &self.tx_bytes,
                    &self.rx_bytes,
                    &self.messages_sent,
                )?;
                if !reply.is_empty() {
                    return Err(Error::InvalidArgument(
                        "unexpected propagation setup response".into(),
                    ));
                }
                Ok(mirrors.ids.len())
            })?
        };
        let call = |rank, req: &Request| {
            pool.call(
                rank,
                OP_PROPAGATE_CONTROL,
                job,
                req.body()?,
                &self.tx_bytes,
                &self.rx_bytes,
                &self.messages_sent,
            )
        };
        let mut stats = PullStats::default();
        let mut residual_l1 = f32::MAX;
        let mut iterations = 0;
        for round in 1..=spec.max_iters {
            let partials = fanout_peers(world, |rank| {
                let req = Request::new(scope(rank), round, Action::Advance);
                let report = req.report(call(rank, &req)?)?;
                let words = if round > 1 && needs.neighbor_state {
                    boundaries[rank] * channels
                } else {
                    0
                };
                if report.traffic.boundary_value_bytes != 4 * words as u64 {
                    return Err(Error::InvalidArgument(
                        "wrong propagation mirror count".into(),
                    ));
                }
                Ok((report.residual()?, report.traffic))
            })?;
            let mut total = 0f64;
            for (diff, traffic) in partials {
                total += diff;
                stats.merge(traffic);
            }
            residual_l1 = total as f32;
            iterations = round;
            if residual_l1 <= spec.tol_l1 {
                break;
            }
        }
        stats.rounds = u64::from(iterations);
        let len = spec.init_state.len();
        let _output = g.resource_budget().reserve_output::<f32>(len)?;
        let _scratch = reserve(4 * len.min(PAGE_ROWS))?;
        let mut states = Vec::new();
        states
            .try_reserve_exact(len)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        for (rank, meta) in metas.iter().enumerate() {
            let count = meta.num_local_nodes * channels;
            if meta.start_node * channels != states.len() {
                return Err(Error::InvalidArgument("noncontiguous owner rows".into()));
            }
            for page in 0..count.div_ceil(PAGE_ROWS) {
                let req = Request::new(scope(rank), iterations, Action::Export(page));
                let data = req.decode(call(rank, &req)?, page_range(count, page)?.len())?;
                states.extend_from_slice(data.values());
            }
        }
        if states.len() != len {
            return Err(Error::InvalidArgument("missing propagation rows".into()));
        }
        stats.result_bytes = 4 * len as u64;
        self.pull_stats
            .lock()
            .map_err(|_| Error::Internal("propagation stats lock".into()))?
            .merge(stats);
        Ok(PropagateResult {
            states,
            channels,
            iterations,
            residual_l1,
        })
    }
}
