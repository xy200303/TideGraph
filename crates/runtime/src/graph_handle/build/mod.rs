//! Bind one kernel per job. Input preparation, streaming and output commits are
//! shared by exact similarity, DOPH and dense-vector construction.

mod options;
pub use options::BuildOpts;
mod plan;
mod resident;
mod shared;
pub use shared::TopKPartition;
mod stream;
pub use plan::TopKPlan;
use std::sync::mpsc;
use std::thread;
pub use stream::{RuleColumn, RulePageStats, ScoredRows, TopKExecution, TopKSource};
use tg_core::CancellationToken;

use super::{FeatureSet, Graph, VectorSet};
use crate::builtin::ensure_builtin_backends;
use crate::checkpoint::{BuildInput, Inputs};
use tg_backend::{
    Engine, KernelOp, SimilarityMode, TopKHeapWorkspace, TopKInput, TopKRequest, VectorPrecision,
    encode_doph_signatures, global_registry, resolve_engine,
};
use tg_core::{CsrGraph, Error, Result, export_graph_graphar};

fn validate(opts: &BuildOpts, min_tau: f32) -> Result<()> {
    if opts.top_k == 0
        || opts.top_k > u32::MAX as usize
        || opts.tile_nodes == 0
        || !(min_tau..=1.0).contains(&opts.threshold_tau)
    {
        return Err(Error::InvalidArgument(format!(
            "expected positive tile_nodes, positive u32 top_k and threshold_tau in [{min_tau}, 1]"
        )));
    }
    if opts.return_disk_scanned && opts.out_dir.is_none() {
        return Err(Error::InvalidArgument(
            "disk output requires out_dir".into(),
        ));
    }
    Ok(())
}

/// A remote writer can only use the output grant already validated by the
/// cluster. No user-supplied checkpoint path crosses the process boundary.
fn shared_checkpoints(backend: &str, opts: &BuildOpts) -> Result<bool> {
    let Some(work) = &opts.work_dir else {
        return Ok(false);
    };
    let parent = opts.out_dir.as_deref().and_then(std::path::Path::parent);
    if !opts.return_disk_scanned || parent != Some(work.as_path()) || work.as_os_str().is_empty() {
        return Err(Error::BackendUnsupported {
            backend: backend.into(),
            algorithm: "build_top_k".into(),
            reason: "Flight checkpoints require work_dir equal to the shared GraphAr output parent"
                .into(),
        });
    }
    tg_core::artifact::check_entry(work, true)?;
    Ok(true)
}

fn finish(
    mut csr: CsrGraph,
    input: BuildInput<'_>,
    opts: &BuildOpts,
    quota: Option<tg_core::Reservation>,
) -> Result<Graph> {
    if csr.node_names.is_none() {
        csr.node_names = match input {
            BuildInput::Features(f) => f.load_node_names()?,
            BuildInput::Vectors(v) => v.node_names.clone(),
        };
    }
    let mut quota = quota;
    if let Some(working) = &mut quota {
        let bytes = csr.estimated_heap_bytes();
        csr = csr.retain_import_quota(working.split(tg_core::Resource::Host, bytes)?)?;
    }
    if let Some(dir) = &opts.out_dir {
        export_graph_graphar(&csr, dir, opts.tile_nodes)?;
    }
    Ok(Graph::from_csr(csr))
}

fn feature_op(mode: SimilarityMode) -> KernelOp {
    match mode {
        SimilarityMode::Exact => KernelOp::Jaccard,
        SimilarityMode::ApproxDoph => KernelOp::MinHash,
    }
}

impl FeatureSet {
    pub(crate) fn build_with_mode(
        &self,
        opts: &BuildOpts,
        mode: SimilarityMode,
        engine: Engine,
    ) -> Result<Graph> {
        ensure_builtin_backends()?;
        validate(opts, 0.0)?;
        if opts.return_disk_scanned {
            return stream::disk_graph(
                TopKSource::Features {
                    features: self,
                    mode,
                },
                opts,
                engine,
            );
        }
        let input = BuildInput::Features(self);
        let n = self.num_nodes();
        let mut effective = opts.clone();
        let snapshot = global_registry().snapshot();
        let (engine, team) = match shared::route(&snapshot, engine, n, &mut effective)? {
            shared::Route::Kernel(local, team) => (local, team),
            shared::Route::Remote(builder) => {
                let (request, labels) = TopKSource::Features {
                    features: self,
                    mode,
                }
                .request(builder.name(), opts)?;
                return finish(builder.build_top_k(request)?, labels, opts, None);
            }
        };
        let opts = &effective;
        let op = feature_op(mode);
        let size = opts.tile_nodes.max(1).min(n);
        let kernel = snapshot.resolve_kernel(&engine, op, size.saturating_mul(size), opts.top_k)?;
        drop(snapshot);
        let job = ResidentOutput {
            team,
            input,
            op,
            opts,
            total_nodes: n,
            mode,
            kernel: kernel.name(),
        };
        let load = |index: usize, inputs: &Inputs| {
            let start = index * size;
            let tile = self.slice_tile(start, size.min(n - start))?;
            inputs.verify(index, &tile)?;
            Ok(tile)
        };
        let idf = self.idf_weights();
        match mode {
            SimilarityMode::Exact => job.run(load, |a, b, ws| {
                kernel.jaccard_tile(a, b, idf, opts.threshold_tau, ws)
            }),
            SimilarityMode::ApproxDoph => job.run(
                |i, inputs| encode_doph_signatures(&load(i, inputs)?, idf, opts.minhash_seed),
                |a, b, ws| kernel.minhash_tile(a, b, opts.threshold_tau, ws),
            ),
        }
    }
}

impl VectorSet {
    /// Build a Top-K Cosine KNN graph from L2-normalized vectors.
    pub fn build_cosine_knn(&self, opts: &BuildOpts) -> Result<Graph> {
        self.build_cosine_knn_on(opts, resolve_engine(None)?)
    }

    /// Build a Top-K Cosine KNN graph on an explicit engine.
    pub fn build_cosine_knn_on(&self, opts: &BuildOpts, engine: Engine) -> Result<Graph> {
        ensure_builtin_backends()?;
        validate(opts, -1.0)?;
        if opts.return_disk_scanned {
            return stream::disk_graph(TopKSource::Normalized(self), opts, engine);
        }
        let input = BuildInput::Vectors(&self.inner);
        let n = self.inner.num_nodes;
        let mut effective = opts.clone();
        let snapshot = global_registry().snapshot();
        let (engine, team) = match shared::route(&snapshot, engine, n, &mut effective)? {
            shared::Route::Kernel(local, team) => (local, team),
            shared::Route::Remote(builder) => {
                let (request, labels) =
                    TopKSource::Normalized(self).request(builder.name(), opts)?;
                return finish(builder.build_top_k(request)?, labels, opts, None);
            }
        };
        let opts = &effective;
        let size = opts.tile_nodes.max(1).min(n);
        let work = size.saturating_mul(size).saturating_mul(self.inner.dim);
        let op = KernelOp::CosineKnn;
        let kernel = snapshot.resolve_kernel(&engine, op, work, opts.top_k)?;
        drop(snapshot);
        let load = |i: usize, _: &Inputs| self.slice_tile(i * size, size.min(n - i * size));
        let job = ResidentOutput {
            team,
            input,
            op,
            opts,
            total_nodes: n,
            mode: SimilarityMode::Exact,
            kernel: kernel.name(),
        };
        match opts.precision {
            VectorPrecision::F32 => job.run(load, |a, b, ws| {
                kernel.cosine_knn_tile(a, b, opts.threshold_tau, ws)
            }),
            VectorPrecision::F16 => job.run(load, |a, b, ws| {
                kernel.cosine_knn_f16_tile(a, b, opts.threshold_tau, ws)
            }),
        }
    }
}

struct ResidentOutput<'a> {
    team: Option<shared::Team>,
    input: BuildInput<'a>,
    op: KernelOp,
    opts: &'a BuildOpts,
    total_nodes: usize,
    mode: SimilarityMode,
    kernel: &'a str,
}

impl ResidentOutput<'_> {
    fn run<T: Send + Sync>(
        self,
        prepare: impl Fn(usize, &Inputs) -> Result<T> + Sync,
        compare: impl Fn(&T, &T, &mut TopKHeapWorkspace) -> Result<()> + Sync,
    ) -> Result<Graph> {
        let opts = self.opts;
        let size = opts.tile_nodes.max(1);
        let count = self.total_nodes.div_ceil(size);
        let streaming = opts.work_dir.is_some()
            || matches!(self.input, BuildInput::Features(f) if f.is_disk_scanned());
        // Checkpoint identity may decode every input shard. Reserve before
        // the first read and hold the same lease through publication.
        let quota = self.admit(streaming)?;
        let inputs = Inputs::open(self.input, opts, self.op, self.kernel)?;
        let prepare = |i| prepare(i, &inputs);
        let resident = if streaming {
            None
        } else {
            Some((0..count).map(&prepare).collect::<Result<Vec<_>>>()?)
        };
        let cancel = CancellationToken::default();
        let fill = |index: usize, ws: &mut TopKHeapWorkspace| {
            if let Some(all) = &resident {
                for incoming in all {
                    compare(&all[index], incoming, ws)?;
                }
                Ok(())
            } else {
                compare_block(index, count, &prepare, &compare, ws, &cancel)
            }
        };
        let csr = resident::build(
            self.team.as_ref(),
            self.total_nodes,
            &inputs,
            opts,
            &cancel,
            fill,
        )?;
        drop(resident);
        let csr = csr.pair_top_k(opts.neighbors, &cancel)?;
        finish(csr, self.input, opts, Some(quota))
    }
}

/// A single producer for memory, GraphAr and checkpoint recovery. The consumer
/// finishes each tile before the next anchor can start. No queue of outputs.
fn produce(
    chunks: std::ops::Range<usize>,
    nodes: usize,
    inputs: &Inputs,
    opts: &BuildOpts,
    cancel: &CancellationToken,
    mut fill: impl FnMut(usize, &mut TopKHeapWorkspace) -> Result<()>,
    mut commit: impl FnMut(usize, CsrGraph) -> Result<()>,
) -> Result<usize> {
    let mut reused = 0;
    let mut heap: Option<TopKHeapWorkspace> = None;
    let size = opts.tile_nodes;
    let checkpoints = inputs.checkpoints.as_ref();
    for index in chunks {
        cancel.check()?;
        let cached = checkpoints.map(|cp| cp.load(index)).transpose()?.flatten();
        let tile = if let Some(tile) = cached {
            reused += 1;
            tile
        } else {
            let start = index * size;
            let rows = size.min(nodes - start);
            let ws = match &mut heap {
                Some(ws) => {
                    ws.reset(start as u32, rows)?;
                    ws
                }
                None => heap.insert(TopKHeapWorkspace::new(start as u32, rows, opts.top_k)?),
            };
            fill(index, ws)?;
            cancel.check()?;
            let tile = ws.finish_tile()?;
            if let Some(cp) = checkpoints {
                cp.publish(index, &tile)?;
            }
            tile
        };
        cancel.check()?;
        commit(index, tile)?;
    }
    cancel.check()?;
    Ok(reused)
}

fn compare_block<T: Send>(
    index: usize,
    count: usize,
    prepare: &(impl Fn(usize) -> Result<T> + Sync),
    compare: &impl Fn(&T, &T, &mut TopKHeapWorkspace) -> Result<()>,
    ws: &mut TopKHeapWorkspace,
    cancel: &CancellationToken,
) -> Result<()> {
    let anchor = prepare(index)?;
    stream_pairs(index, count, prepare, |incoming| {
        cancel.check()?;
        compare(&anchor, incoming.unwrap_or(&anchor), ws)
    })
}

/// Rendezvous allows exactly one pending preparation. Drop the receiver before
/// joining on every exit path so a failed kernel cannot strand the producer.
fn stream_pairs<T: Send>(
    anchor: usize,
    count: usize,
    prepare: &(impl Fn(usize) -> Result<T> + Sync),
    mut visit: impl FnMut(Option<&T>) -> Result<()>,
) -> Result<()> {
    if count == 1 {
        return visit(None);
    }
    // A Rayon worker must not park on an I/O producer which may itself use
    // that same pool (normalization or MinHash). This also covers a local
    // build embedded in a single-thread Rayon pool.
    if rayon::current_thread_index().is_some() {
        for i in 0..count {
            if i == anchor {
                visit(None)?;
            } else {
                visit(Some(&prepare(i)?))?;
            }
        }
        return Ok(());
    }
    thread::scope(|scope| {
        let (tx, rx) = mpsc::sync_channel(0);
        let producer = scope.spawn(move || -> Result<()> {
            for i in 0..count {
                if i != anchor && tx.send(prepare(i)?).is_err() {
                    break;
                }
            }
            Ok(())
        });
        let mut received = rx.iter();
        let status = (0..count).try_for_each(|i| {
            if i == anchor {
                return visit(None);
            }
            let Some(tile) = received.next() else {
                return Err(Error::Internal("input producer closed early".into()));
            };
            visit(Some(&tile))
        });
        drop(rx);
        producer
            .join()
            .map_err(|_| Error::Internal("input producer panicked".into()))??;
        status
    })
}
