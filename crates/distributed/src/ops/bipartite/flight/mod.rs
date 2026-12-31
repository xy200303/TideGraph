//! Idempotent two-phase worker. A read never mutates a node score. A
//! duplicate gather must be byte-identical to the last committed gather.
use super::{Input, Owner, invalid};
use crate::{
    memory::reserve,
    protocol::{OP_BIP_ADVANCE, OP_BIP_INSTALL, OP_BIP_READ, Payload, ipc, lists},
};
use arrow_array::{Float32Array, Int64Array, UInt32Array};
use arrow_schema::DataType::{Float32, Int64, UInt32};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, RwLock},
};
use tg_backend::Engine;
use tg_core::{EntityTileShard, Error, Result, artifact::Fingerprint};

#[cfg(test)]
mod tests;
const KEY: &str = "tg.implicit_ppr";
const LIMIT: usize = 8192;
const INPUT: ipc::Layout = &[
    ("indptr", Int64),
    ("indices", UInt32),
    ("weights", Float32),
    ("idf", Float32),
    ("seed", Float32),
];
const VALUES: ipc::Layout = &[("scores", Float32)];

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Scope {
    pub job: u64,
    pub rank: usize,
    pub start: u32,
    pub nodes: usize,
    pub features: usize,
    pub alpha_bits: u32,
    pub rounds: u32,
}
#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) enum Phase {
    Scatter,
    Gather,
    Export,
}
#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Step {
    pub scope: Scope,
    pub round: u32,
    pub phase: Phase,
}

impl Scope {
    pub fn encode(self, input: Input) -> Result<Payload> {
        let t = input.tile;
        ipc::encode(
            KEY,
            LIMIT,
            &self,
            INPUT,
            vec![
                Arc::new(Int64Array::from(t.indptr)),
                Arc::new(UInt32Array::from(t.indices)),
                Arc::new(Float32Array::from(t.node_weight_sums)),
                Arc::new(Float32Array::from(input.idf)),
                Arc::new(Float32Array::from(input.seed)),
            ],
        )
    }
    fn check(&self, job: u64) -> Result<ipc::Layout> {
        if self.job != job
            || self.nodes == 0
            || self.nodes > u32::MAX as usize - self.start as usize
            || self.features > u32::MAX as usize
            || self.rounds == 0
            || !(0.0..1.0).contains(&f32::from_bits(self.alpha_bits))
        {
            return Err(invalid("wrong installation identity"));
        }
        Ok(INPUT)
    }
    pub fn step(self, round: u32, phase: Phase) -> Step {
        Step {
            scope: self,
            round,
            phase,
        }
    }
}
impl Step {
    pub fn control(&self) -> Result<Bytes> {
        Ok(serde_json::to_vec(self)?.into())
    }
    pub fn encode(&self, scalar: f32, values: Vec<f32>) -> Result<Payload> {
        ipc::encode(
            KEY,
            LIMIT,
            &(self, scalar.to_bits()),
            VALUES,
            vec![Arc::new(Float32Array::from(values))],
        )
    }
    pub fn decode(&self, bytes: Bytes) -> Result<(f32, Float32Array)> {
        let size = if self.phase == Phase::Export {
            self.scope.nodes
        } else {
            self.scope.features
        };
        if bytes.len() > ipc::encoded_bound(4 * size, LIMIT) {
            return Err(invalid("oversized response"));
        }
        let ((_, bits), batch) = ipc::read(KEY, LIMIT, bytes, |(step, _): &(Step, u32)| {
            if step != self {
                return Err(invalid("unexpected scores"));
            }
            Ok(VALUES)
        })?;
        let values = lists::column::<Float32Array>(&batch, 0)?;
        let scalar = f32::from_bits(bits);
        if values.len() != size
            || !scalar.is_finite()
            || scalar < 0.
            || (self.phase == Phase::Export && scalar != 0.)
        {
            return Err(invalid("score dimensions or scalar"));
        }
        Ok((scalar, values.clone()))
    }
    pub fn residual(&self, bytes: &[u8]) -> Result<f32> {
        if bytes.len() > 1024 {
            return Err(invalid("oversized receipt"));
        }
        let (step, bits): (Self, u32) = serde_json::from_slice(bytes)?;
        let diff = f32::from_bits(bits);
        if step != *self || !diff.is_finite() || diff < 0. {
            return Err(invalid("wrong gather receipt"));
        }
        Ok(diff)
    }
}

fn identity(bytes: &[u8]) -> String {
    let mut hash = Fingerprint::new("tg.implicit_ppr.v1");
    hash.bytes(bytes);
    hash.finish()
}
fn lock_error<T>(_: std::sync::PoisonError<T>) -> Error {
    Error::Internal("implicit_ppr lock".into())
}

struct State {
    owner: Owner,
    round: u32,
    pending: bool,
    receipt: Option<(String, f32)>,
}
struct Job {
    installed: String,
    scope: Scope,
    state: Mutex<State>,
}

impl Job {
    fn install(engine: &Engine, job: u64, installed: String, data: Bytes) -> Result<Self> {
        let (scope, batch) = ipc::read(KEY, LIMIT, data, |s: &Scope| s.check(job))?;
        let n = scope.nodes;
        let ptr = lists::column::<Int64Array>(&batch, 0)?.values();
        let indices = lists::column::<UInt32Array>(&batch, 1)?.values();
        let sums = lists::column::<Float32Array>(&batch, 2)?.values();
        let idf = lists::column::<Float32Array>(&batch, 3)?.values();
        let seed = lists::column::<Float32Array>(&batch, 4)?.values();
        if ptr.len() != n + 1
            || sums.len() != n
            || seed.len() != n
            || idf.len() != scope.features
            || indices.len() > u32::MAX as usize
            || ptr.first() != Some(&0)
            || ptr.last() != Some(&(indices.len() as i64))
            || ptr.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err(invalid("invalid installation columns"));
        }
        let input_memory = reserve(8 + 4 * (5 * n + indices.len() + idf.len()))?;
        let tile = EntityTileShard {
            start_node_id: scope.start,
            num_nodes: n,
            num_entities: idf.len(),
            indptr: ptr.to_vec(),
            indices: indices.to_vec(),
            node_weight_sums: sums.to_vec(),
            degrees: ptr
                .windows(2)
                .map(|pair| (pair[1] - pair[0]) as u32)
                .collect(),
        };
        let owner = Owner::bind(
            engine,
            Input {
                tile,
                idf: idf.to_vec(),
                seed: seed.to_vec(),
            },
            input_memory,
        )?;
        Ok(Self {
            scope,
            installed,
            state: Mutex::new(State {
                owner,
                round: 0,
                pending: false,
                receipt: None,
            }),
        })
    }

    fn read(&self, data: &[u8]) -> Result<Bytes> {
        if data.len() > 1024 {
            return Err(invalid("oversized control"));
        }
        let step: Step = serde_json::from_slice(data)?;
        if step.scope != self.scope || step.round == 0 || step.round > self.scope.rounds {
            return Err(invalid("wrong read scope"));
        }
        let mut state = self.state.lock().map_err(lock_error)?;
        match step.phase {
            Phase::Scatter if state.round.checked_add(1) == Some(step.round) => {
                let _scratch = reserve(4 * self.scope.features)?;
                let mut z = tg_backend::symmetric::column(self.scope.features, 0.)?;
                let dangling = state.owner.scatter(&mut z)?;
                let out = step.encode(dangling, z)?.into_bytes();
                state.pending = true;
                Ok(out)
            }
            Phase::Export if state.round == step.round && !state.pending => {
                let _scratch = reserve(4 * self.scope.nodes)?;
                Ok(step
                    .encode(0., tg_core::workspace::staging::copy(&state.owner.current)?)?
                    .into_bytes())
            }
            _ => Err(invalid("wrong read sequence")),
        }
    }

    fn advance(&self, data: Bytes) -> Result<Bytes> {
        let digest = identity(&data);
        let mut state = self.state.lock().map_err(lock_error)?;
        let (step, diff) = if let Some((prev, diff)) = &state.receipt
            && *prev == digest
        {
            (self.scope.step(state.round, Phase::Gather), *diff)
        } else {
            let round = state
                .round
                .checked_add(1)
                .ok_or_else(|| invalid("round overflow"))?;
            if !state.pending || round > self.scope.rounds {
                return Err(invalid("gather before scatter"));
            }
            let step = self.scope.step(round, Phase::Gather);
            let (restart, scaled) = step.decode(data)?;
            let diff = state.owner.advance(
                restart,
                f32::from_bits(self.scope.alpha_bits),
                scaled.values(),
            )?;
            state.round = round;
            state.pending = false;
            state.receipt = Some((digest, diff));
            (step, diff)
        };
        Ok(serde_json::to_vec(&(step, diff.to_bits()))?.into())
    }
}

#[derive(Default)]
pub(crate) struct Jobs(RwLock<HashMap<u64, Arc<Job>>>);
impl Jobs {
    pub fn handle(&self, engine: &Engine, op: u32, id: u64, data: Bytes) -> Result<Bytes> {
        let active = self.0.read().map_err(lock_error)?.get(&id).cloned();
        if op == OP_BIP_INSTALL {
            let hash = identity(&data);
            let job = if let Some(found) = active {
                found
            } else {
                let new = Arc::new(Job::install(engine, id, hash.clone(), data)?);
                self.0
                    .write()
                    .map_err(lock_error)?
                    .entry(id)
                    .or_insert(new)
                    .clone()
            };
            if job.installed != hash {
                return Err(invalid("conflicting install"));
            }
            return Ok(serde_json::to_vec(&job.scope)?.into());
        }
        let job = active.ok_or_else(|| invalid("missing installation"))?;
        match op {
            OP_BIP_READ => job.read(&data),
            OP_BIP_ADVANCE => job.advance(data),
            _ => Err(invalid("unknown operation")),
        }
    }
    pub fn release(&self, id: u64) -> Result<()> {
        self.0.write().map_err(lock_error)?.remove(&id);
        Ok(())
    }
}
