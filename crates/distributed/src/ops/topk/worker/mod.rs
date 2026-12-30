//! Per-job state, never shared across distinct jobs or feature encodings.
//! Control retries may repeat the last upload or computation only. There is
//! no kernel execution before the complete ordered input has been verified.
mod execute;
mod recovery;
mod split;
mod tile;
use super::{
    Completion, Method, Plan, Start, Task, VERSION, advance, capacity, invalid,
    ipc::{self, Data},
    page_id,
};
use crate::protocol::WorkerStorage;
use crate::{
    memory::reserve,
    protocol::{OP_TOP_K_INSTALL, OP_TOP_K_RUN, OP_TOP_K_START, OP_TOP_K_WRITE, Payload},
};
use bytes::Bytes;
use std::{
    collections::HashMap,
    path::Path,
    sync::{Arc, Mutex},
};
use tg_backend::{
    DophSignatureShard, Engine, KernelPlugin, TopKHeapWorkspace, encode_doph_signatures,
    global_registry,
};
use tg_core::workspace::{BlockCounters, BlockStore};
use tg_core::{
    CancellationToken, EntityTileShard, Error, Reservation, Result, SharedOutput, VectorTileShard,
};
use tile::Tile;

struct Job {
    plan: Plan,
    rank: usize,
    output: Option<SharedOutput>,
    largest_block_bytes: usize,
    kernel: Arc<dyn KernelPlugin>,
    candidates: BlockStore<Tile>,
    idf: Vec<f32>,
    snapshot: String,
    previous: Option<String>,
    recovery: Option<String>,
    received: usize,
    completed: usize,
    heap: TopKHeapWorkspace,
    quota: Reservation,
}

#[derive(Default)]
pub(crate) struct Workers(Mutex<HashMap<u64, Arc<Active>>>, Arc<BlockCounters>);

struct Active {
    state: Mutex<Phase>,
    cancel: CancellationToken,
}

/// A completed writer retains only its receipt until release. Other workers
/// can use its candidate and scratch memory while finishing their own ranges.
enum Phase {
    Computing(Box<Job>),
    Sealed {
        rank: usize,
        receipt: Box<Completion>,
        _quota: Reservation,
    },
}

impl Phase {
    fn computing(&mut self) -> Result<&mut Job> {
        match self {
            Self::Computing(job) => Ok(job),
            Self::Sealed { .. } => Err(invalid("job is sealed")),
        }
    }

    fn write(&mut self, task: Task<'_>, root: &Path, cancel: &CancellationToken) -> Result<Bytes> {
        if let Self::Computing(job) = self {
            let receipt = job.seal(&task, root, cancel)?;
            *self = Self::Sealed {
                rank: job.rank,
                receipt: Box::new(receipt),
                _quota: job.quota.split(tg_core::Resource::Host, 4096)?,
            };
        }
        // Cache the receipt before admitting the response. Quota failure must
        // permit a retry without recreating files or pinning transport bytes.
        match self {
            Self::Sealed { rank, receipt, .. }
                if *rank == task.index && receipt.snapshot == task.snapshot =>
            {
                Ok(Payload::admit(serde_json::to_vec(receipt)?.into())?.into_bytes())
            }
            _ => Err(invalid("stale partition request")),
        }
    }
}

fn poisoned<T>(_: T) -> Error {
    Error::Internal("Top-K worker lock poisoned".into())
}

impl Workers {
    pub(crate) fn stats(&self) -> tg_core::workspace::BlockIo {
        self.1.stats()
    }

    pub(crate) fn count(&self) -> Result<usize> {
        Ok(self.0.lock().map_err(poisoned)?.len())
    }

    pub(crate) fn release(&self, job: u64) -> Result<()> {
        let retired = self.0.lock().map_err(poisoned)?.remove(&job);
        if let Some(job) = retired {
            job.cancel.cancel();
        }
        Ok(())
    }

    pub(crate) fn handle(
        &self,
        engine: &Engine,
        op: u32,
        job: u64,
        body: Bytes,
        storage: &WorkerStorage,
    ) -> Result<Bytes> {
        let root = storage.output_root.as_deref();
        if op == OP_TOP_K_START {
            if body.len() > 4096 {
                return Err(invalid("oversized plan"));
            }
            let start: Start =
                serde_json::from_slice(&body).map_err(|_| invalid("malformed plan"))?;
            start.plan.check()?;
            if start.plan.job != job || start.rank >= start.plan.workers {
                return Err(invalid("wrong start identity"));
            }
            if let Some(output) = &start.output {
                let plan = start.plan;
                output.verify(
                    root.ok_or_else(|| invalid("worker output grant required"))?,
                    &plan.identity()?,
                    plan.nodes,
                    plan.tile_nodes,
                )?;
            }
            let current = self.0.lock().map_err(poisoned)?.get(&job).cloned();
            let state = match current {
                Some(state) => state,
                None => {
                    let next = Arc::new(Active {
                        state: Mutex::new(Phase::Computing(Box::new(Job::new(
                            engine,
                            &start,
                            storage,
                            Arc::clone(&self.1),
                        )?))),
                        cancel: CancellationToken::default(),
                    });
                    self.0
                        .lock()
                        .map_err(poisoned)?
                        .entry(job)
                        .or_insert(next)
                        .clone()
                }
            };
            let state = state.state.lock().map_err(poisoned)?;
            let Phase::Computing(state) = &*state else {
                return Err(invalid("job is sealed"));
            };
            if state.output != start.output
                || state.plan != start.plan
                || state.rank != start.rank
                || state.received != 0
            {
                return Err(invalid("conflicting or stale start"));
            }
            return state.ack();
        }
        let state = self
            .0
            .lock()
            .map_err(poisoned)?
            .get(&job)
            .cloned()
            .ok_or_else(|| invalid("unknown or released job"))?;
        let cancel = &state.cancel;
        let mut state = state.state.lock().map_err(poisoned)?;
        cancel.check()?;
        match op {
            OP_TOP_K_INSTALL => state.computing()?.install(body),
            OP_TOP_K_RUN | OP_TOP_K_WRITE if body.len() <= 4096 => {
                let task: Task<'_> =
                    serde_json::from_slice(&body).map_err(|_| invalid("malformed task"))?;
                if task.job != job || task.version != VERSION {
                    return Err(invalid("wrong task identity"));
                }
                if op == OP_TOP_K_WRITE {
                    state.write(
                        task,
                        root.ok_or_else(|| invalid("worker output grant required"))?,
                        cancel,
                    )
                } else {
                    state.computing()?.run(task, cancel)
                }
            }
            _ => Err(invalid("unexpected build request")),
        }
    }
}

impl Job {
    fn new(
        engine: &Engine,
        start: &Start,
        storage: &WorkerStorage,
        io: Arc<BlockCounters>,
    ) -> Result<Self> {
        let plan = start.plan;
        let rows = plan.tile_nodes;
        let dense = matches!(plan.method, Method::Cosine { .. });
        let work = rows
            .saturating_mul(rows)
            .saturating_mul(if dense { plan.width } else { 1 });
        let kernel = global_registry().resolve_kernel(engine, plan.op(), work, plan.top_k)?;
        let ids = if dense { 0 } else { plan.width };
        let bytes = rows
            .saturating_mul(plan.top_k)
            .saturating_mul(16)
            .saturating_add(rows.saturating_mul(32))
            .saturating_add(ids.saturating_mul(4))
            .saturating_add(65536);
        let quota = reserve(bytes)?;
        let root = storage
            .scratch_dir
            .clone()
            .unwrap_or_else(std::env::temp_dir);
        let candidates = BlockStore::new(plan.tiles(), &root, tg_core::process_budget(), io)?;
        Ok(Self {
            plan,
            rank: start.rank,
            output: start.output.clone(),
            recovery: start
                .output
                .as_ref()
                .and_then(SharedOutput::checkpoint_labels)
                .map(|labels| recovery::initial(plan, start.rank, kernel.name(), labels))
                .transpose()?,
            largest_block_bytes: 0,
            kernel,
            candidates,
            idf: capacity(ids)?,
            snapshot: plan.identity()?,
            previous: None,
            received: 0,
            completed: 0,
            heap: TopKHeapWorkspace::new(0, rows, plan.top_k)?,
            quota,
        })
    }

    fn ack(&self) -> Result<Bytes> {
        Ok(Payload::admit(Bytes::copy_from_slice(self.snapshot.as_bytes()))?.into_bytes())
    }

    fn install(&mut self, body: Bytes) -> Result<Bytes> {
        if self.completed != 0 {
            return Err(invalid("late input"));
        }
        let id = page_id(&body);
        if self.previous.as_ref() == Some(&id) {
            return self.ack();
        }
        if self.received >= self.plan.dictionary() + self.plan.pages() {
            return Err(invalid("all inputs already installed"));
        }
        let snapshot = advance(&self.snapshot, &id);
        // Allow an alignment copy plus the typed vectors retained by the
        // kernel. Never pin the caller's Flight buffer for the job lifetime.
        let plan = self.plan;
        let count = if self.received < plan.dictionary() {
            0
        } else {
            plan.page(self.received - plan.dictionary())?
                .len()
                .div_ceil(plan.tile_nodes)
        };
        let scratch = reserve(
            body.len()
                .saturating_mul(2)
                .saturating_add(count * (size_of::<Tile>() + 8))
                .saturating_add(65536),
        )?;
        let data = ipc::input(self.plan, self.received, body)?;
        if let Data::Features(tile) = &data
            && (self.idf.len() != self.plan.width
                || (0..tile.num_nodes).any(|i| {
                    let sum = tile
                        .row_entities(i)
                        .iter()
                        .fold(0f32, |s, &id| s + self.idf[id as usize]);
                    sum.to_bits() != tile.node_weight_sums[i].to_bits()
                }))
        {
            return Err(invalid("feature sums disagree with dictionary"));
        }
        let recovery = self
            .recovery
            .as_deref()
            .map(|key| recovery::next(key, self.received, &data))
            .transpose()?;
        match (plan.method, data) {
            (_, Data::Dictionary(weights)) => self.idf.extend_from_slice(&weights),
            (Method::Jaccard, Data::Features(tile)) => {
                let mut tiles = capacity(count)?;
                split::features(tile, plan.tile_nodes, |part| {
                    self.largest_block_bytes = self.largest_block_bytes.max(part.size_bytes());
                    tiles.push(Tile::Exact(part));
                    Ok(())
                })?;
                self.candidates.append(tiles, scratch)?;
            }
            (Method::MinHash { seed }, Data::Features(tile)) => {
                let mut tiles = capacity(count)?;
                let bytes = tile.num_nodes * (tg_backend::SIG_WORDS * size_of::<u64>() + 1);
                let signature = reserve(bytes)?;
                split::features(tile, plan.tile_nodes, |part| {
                    tiles.push(Tile::Signatures(encode_doph_signatures(
                        &part, &self.idf, seed,
                    )?));
                    Ok(())
                })?;
                self.candidates.append(tiles, signature)?;
            }
            (Method::Cosine { .. }, Data::Vectors(tile)) => {
                let mut tiles = capacity(count)?;
                split::vectors(tile, plan.tile_nodes, &mut tiles)?;
                self.candidates.append(tiles, scratch)?;
            }
            _ => return Err(invalid("wrong input kind")),
        }
        self.recovery = recovery;
        self.previous = Some(id);
        self.snapshot = snapshot;
        self.received += 1;
        self.ack()
    }
}
