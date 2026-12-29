//! Reduce in owner order over compact feature lists. With K distinct
//! (owner,feature) pairs, payload is 8*K bytes per round, independent of
//! the number of unused dictionary entries. See TRAFFIC_MODEL_REMOTE_BIPARTITE.
use crate::cluster::{ClusterMode, DistributedClusterPlugin};
use crate::coordinator::{RemoteJobGuard, fanout_items, next_job_id};
use crate::{
    memory::reserve,
    ops::bipartite::{
        Input, Owner,
        flight::{Phase, Scope},
        invalid,
    },
    protocol::{OP_BIP_ADVANCE, OP_BIP_INSTALL, OP_BIP_READ, Payload, PeerConnectionPool},
};
use rayon::prelude::*;
use tg_backend::{ImplicitPprResult, symmetric::column};
use tg_core::{Resident, Result};
use tg_model::FeatureView;

struct Remote<'a> {
    cluster: &'a DistributedClusterPlugin,
    pool: &'a PeerConnectionPool,
    scope: Scope,
}
impl Remote<'_> {
    fn call(&self, op: u32, payload: Payload) -> Result<bytes::Bytes> {
        let c = self.cluster;
        self.pool.call_prepared(
            self.scope.rank,
            op,
            self.scope.job,
            payload,
            &c.tx_bytes,
            &c.rx_bytes,
            &c.messages_sent,
        )
    }
    fn read(&self, round: u32, phase: Phase, out: &mut [f32]) -> Result<f32> {
        let step = self.scope.step(round, phase);
        let data = self.call(OP_BIP_READ, Payload::admit(step.control()?)?)?;
        let (mass, values) = step.decode(data)?;
        out.copy_from_slice(values.values());
        Ok(mass)
    }
}

enum Endpoint<'a> {
    Local(Box<Owner>),
    Flight(Remote<'a>),
}

struct Partition<'a> {
    endpoint: Endpoint<'a>,
    keys: Vec<u32>,
    values: Vec<f32>,
    _memory: Resident,
}
impl Partition<'_> {
    fn scatter(&mut self, round: u32) -> Result<f32> {
        match &self.endpoint {
            Endpoint::Local(owner) => owner.scatter(&mut self.values),
            Endpoint::Flight(worker) => worker.read(round, Phase::Scatter, &mut self.values),
        }
    }
    fn advance(
        &mut self,
        round: u32,
        restart: f32,
        alpha: f32,
        z: &[f32],
        inv: &[f32],
    ) -> Result<f32> {
        for (x, &k) in self.values.iter_mut().zip(&self.keys) {
            *x = z[k as usize] * inv[k as usize];
        }
        match &mut self.endpoint {
            Endpoint::Local(owner) => owner.advance(restart, alpha, &self.values),
            Endpoint::Flight(worker) => {
                let step = worker.scope.step(round, Phase::Gather);
                let _scratch = reserve(4 * self.values.len())?;
                let data = step.encode(restart, self.values.clone())?;
                step.residual(&worker.call(OP_BIP_ADVANCE, data)?)
            }
        }
    }
    fn export(&self, round: u32, out: &mut [f32]) -> Result<()> {
        match &self.endpoint {
            Endpoint::Local(owner) => out.copy_from_slice(&owner.current),
            Endpoint::Flight(worker) => {
                worker.read(round, Phase::Export, out)?;
            }
        }
        Ok(())
    }
}

fn dispatch<'a>(
    parts: &mut [Partition<'a>],
    f: impl Fn(&mut Partition<'a>) -> Result<f32> + Send + Sync,
) -> Result<f32> {
    let partials = if matches!(
        parts.first().map(|p| &p.endpoint),
        Some(Endpoint::Flight(_))
    ) {
        fanout_items(parts.iter_mut(), f)?
    } else {
        parts.par_iter_mut().map(f).collect::<Result<Vec<_>>>()?
    };
    Ok(partials.into_iter().sum())
}

impl DistributedClusterPlugin {
    pub(crate) fn run_bipartite(
        &self,
        features: &FeatureView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<ImplicitPprResult> {
        if !(0.0..1.0).contains(&alpha) || seeds.is_empty() {
            return Err(invalid("expected damping in [0,1) and nonempty seeds"));
        }
        let (nodes, idf): (usize, &[f32]) = match features {
            FeatureView::InMemory(b) => (b.num_nodes, &b.idf_weights),
            FeatureView::DiskSharded(c) => (c.num_nodes, &c.idf_weights),
        };
        let d = idf.len();
        if nodes > u32::MAX as usize || d > u32::MAX as usize {
            return Err(invalid("graph domain exceeds u32"));
        }
        let ws = features.workspace();
        let reserve_host = |bytes: usize| {
            features.resource_budget().reserve_measured(
                &[(tg_core::Resource::Host, bytes)],
                tg_core::Headroom::measure_host,
            )
        };
        if nodes == 0 {
            return Ok(ImplicitPprResult {
                node_scores: Default::default(),
                entity_scores: ws.alloc_filled::<f32>(d, 0.)?.into_result()?,
                iterations: 0,
                residual_l1: 0.,
            });
        }

        let mut scores = ws.alloc_filled::<f32>(nodes, 0.0f32)?;
        for &id in seeds {
            *scores
                .as_mut_slice()
                .get_mut(id as usize)
                .ok_or_else(|| invalid("seed outside graph"))? += 1.;
        }
        let total: f32 = scores.as_slice().iter().sum();
        for x in scores.as_mut_slice() {
            *x /= total;
        }
        let mut df = ws.alloc_filled::<u32>(d, 0u32)?;
        let width = nodes.div_ceil(self.world_size());
        let disk_bytes = match features {
            FeatureView::DiskSharded(c) => c.tile_read_bound(width)?,
            FeatureView::InMemory(_) => 0,
        };
        let rounds = max_iters.max(1);
        let job = next_job_id();
        let _guard = match &self.mode {
            ClusterMode::InProc { .. } => None,
            ClusterMode::TcpPeers { pool } => Some(RemoteJobGuard::new(self, pool, job)),
        };
        let mut parts = Vec::with_capacity(nodes.div_ceil(width));
        // Read and install one range at a time. Remote CSR and seed columns
        // need not remain live on the coordinator during subsequent uploads.
        for (rank, start) in (0..nodes).step_by(width).enumerate() {
            let end = (start + width).min(nodes);
            let n = end - start;
            let (input, keys, input_memory) = {
                let read_bytes = match features {
                    FeatureView::InMemory(b) => {
                        let e = b.indptr[end]
                            .checked_sub(b.indptr[start])
                            .and_then(|x| usize::try_from(x).ok())
                            .ok_or_else(|| invalid("invalid row interval"))?;
                        8 + 20 * n + 12 * e
                    }
                    FeatureView::DiskSharded(_) => disk_bytes.saturating_mul(5),
                };
                let scratch = reserve_host(read_bytes)?;
                let tile = match features {
                    FeatureView::InMemory(b) => b.slice_tile(start, n)?,
                    FeatureView::DiskSharded(c) => c.slice_tile(start, n)?,
                };
                if tile.start_node_id as usize != start || tile.num_nodes != n {
                    return Err(invalid("wrong feature range"));
                }
                let (input, keys) =
                    Input::project(tile, idf, &scores.as_slice()[start..end], df.as_mut_slice())?;
                (input, keys, scratch)
            };
            let k = keys.len();
            let workspace = 4 * (keys.capacity() + k);
            let memory = reserve_host(workspace)?;
            let values = column(k, 0.)?;
            let endpoint = match &self.mode {
                ClusterMode::InProc { local_engine, .. } => {
                    Endpoint::Local(Box::new(Owner::bind(local_engine, input, input_memory)?))
                }
                ClusterMode::TcpPeers { pool } => {
                    let scope = Scope {
                        job,
                        rank,
                        start: start as u32,
                        nodes: n,
                        features: k,
                        alpha_bits: alpha.to_bits(),
                        rounds,
                    };
                    let remote = Remote {
                        cluster: self,
                        pool,
                        scope,
                    };
                    let reply = remote.call(OP_BIP_INSTALL, scope.encode(input)?)?;
                    if reply.len() > 1024 || serde_json::from_slice::<Scope>(&reply)? != scope {
                        return Err(invalid("incorrect owner receipt"));
                    }
                    Endpoint::Flight(remote)
                }
            };
            parts.push(Partition {
                endpoint,
                keys,
                values,
                _memory: memory.into_resident(workspace)?,
            });
        }
        let mut inv = ws.with_capacity::<f32>(d)?;
        inv.resize(d, 0.0)?;
        for (out, &n) in inv.as_mut_slice().iter_mut().zip(df.as_slice().iter()) {
            *out = if n == 0 { 0. } else { 1. / n as f32 };
        }
        drop(df);
        let pairs = parts.iter().map(|part| part.keys.len()).sum::<usize>();
        let mut z = ws.alloc_filled::<f32>(d, 0.)?;
        let mut residual = f32::MAX;
        let mut iterations = 0;
        for round in 1..=rounds {
            let dangling = dispatch(&mut parts, |part| part.scatter(round))?;
            if round > 1 {
                let z_mut = z.as_mut_slice();
                if pairs < d {
                    for part in &parts {
                        for &k in &part.keys {
                            z_mut[k as usize] = 0.;
                        }
                    }
                } else {
                    z_mut.fill(0.);
                }
            }
            {
                let z_mut = z.as_mut_slice();
                for part in &parts {
                    for (&id, &value) in part.keys.iter().zip(&part.values) {
                        z_mut[id as usize] += value;
                    }
                }
            }
            let restart = (1. - alpha) + alpha * dangling;
            let z_ref = z.as_slice();
            let inv_ref = inv.as_slice();
            residual = dispatch(&mut parts, |part| {
                part.advance(round, restart, alpha, z_ref, inv_ref)
            })?;
            iterations = round;
            if residual <= tol {
                break;
            }
        }
        for (part, out) in parts.iter().zip(scores.as_mut_slice().chunks_mut(width)) {
            part.export(iterations, out)?;
        }
        drop(parts);
        drop(inv);
        Ok(ImplicitPprResult {
            node_scores: scores.into_result()?,
            entity_scores: z.into_result()?,
            iterations,
            residual_l1: residual,
        })
    }
}
