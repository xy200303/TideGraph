//! Scalar rules over a private shared Arrow IPC file. One task and a
//! sealed receipt per owner, O(P * rule size) Flight bytes. File I/O is
//! separate: one verification scan per worker, then one target scan per
//! anchor tile. No candidate columns or output edges travel over Flight.
use crate::{
    cluster::DistributedClusterPlugin,
    coordinator::{fanout_peers, next_job_id},
    memory::reserve,
    ops::topk::Completion,
    protocol::{OP_RULE_WRITE, Payload, WorkerStorage},
};
use arrow_array::RecordBatch;
use arrow_ipc::{reader::FileReader, writer::FileWriter};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use tg_backend::{
    EdgeKernelSpec, Engine, KernelOp, NodeFeatureTable, RuleBlockPair, RulePages,
    TopKHeapWorkspace, TopKReceipt, top_k_range,
};
use tg_core::{
    CancellationToken, Error, Result, SharedOutput, StreamingGraphArWriter, artifact::Fingerprint,
};

fn invalid() -> Error {
    Error::InvalidArgument("invalid remote rule partition".into())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Assignment {
    version: u16,
    job: u64,
    nodes: usize,
    workers: usize,
    digest: String,
    spec: String,
}

impl Assignment {
    fn identity(&self) -> Result<String> {
        let mut hash = Fingerprint::new("tg/distributed-rules/v1");
        hash.bytes(&serde_json::to_vec(self)?);
        Ok(hash.finish())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    assignment: Assignment,
    rank: usize,
    output: SharedOutput,
}

impl DistributedClusterPlugin {
    pub(crate) fn remote_rules(
        &self,
        input: RulePages<'_>,
        writer: &mut StreamingGraphArWriter,
        cancel: &CancellationToken,
    ) -> Result<Vec<TopKReceipt>> {
        let _ = crate::transport::TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL;
        let (pool, root) = self.shared_output()?;
        let nodes = input.nodes;
        if nodes == 0 {
            return Ok(vec![]);
        }
        let step = input.spec.tile_nodes;
        let tiles = nodes.div_ceil(step);
        let workers = pool.len().min(tiles);
        let digest = writer.stage_rule_input(cancel, |file| {
            let first = (input.read)(0, step.min(nodes))?;
            let mut out = FileWriter::try_new(file, &first.schema())?;
            out.write(&first)?;
            drop(first);
            for start in (step..nodes).step_by(step) {
                cancel.check()?;
                out.write(&(input.read)(start, step.min(nodes - start))?)?;
            }
            out.finish()?;
            Ok(())
        })?;
        let job = next_job_id();
        let assignment = Assignment {
            version: 1,
            job,
            nodes,
            workers,
            digest,
            spec: input.spec.to_json()?,
        };
        let key = assignment.identity()?;
        let output = writer.share(root, key.clone(), input.shared_checkpoints, cancel)?;
        let receipts = fanout_peers(workers, |rank| {
            cancel.check()?;
            let raw = serde_json::to_vec(
                &serde_json::json!({"assignment":&assignment,"rank":rank,"output":&output}),
            )?;
            if raw.len() > MAX_TASK_BYTES {
                return Err(invalid());
            }
            let size = raw.len();
            let reply = pool.call_prepared(
                rank,
                OP_RULE_WRITE,
                job,
                Payload::admit(raw.into())?,
                &self.tx_bytes,
                &self.rx_bytes,
                &self.messages_sent,
            )?;
            if reply.len() > 4096 {
                return Err(invalid());
            }
            let receipt: Completion = serde_json::from_slice(&reply)?;
            if receipt.snapshot != key
                || (!input.shared_checkpoints && receipt.checkpoint_hits != 0)
            {
                return Err(invalid());
            }
            cancel.check()?;
            let chunks = top_k_range(tiles, workers, rank)?;
            let count = chunks
                .len()
                .checked_sub(receipt.checkpoint_hits)
                .ok_or_else(invalid)?;
            let partition = writer.bind_shared(receipt.partition, chunks, input.spec.top_k)?;
            let mut stats = self
                .top_k_stats
                .lock()
                .map_err(|_| Error::Internal("rule stats lock".into()))?;
            stats.anchor_tasks += count as u64;
            stats.checkpoint_hits += receipt.checkpoint_hits as u64;
            stats.task_bytes += size as u64;
            stats.partition_receipts += 1;
            stats.receipt_bytes += reply.len() as u64;
            Ok(TopKReceipt {
                partition,
                kernel: receipt.kernel,
                checkpoint_hits: receipt.checkpoint_hits,
            })
        })?;
        cancel.check()?;
        writer.discard_rule_input()?;
        Ok(receipts)
    }
}

const MAX_TASK_BYTES: usize = 1 << 20;

pub(crate) fn serve(
    engine: &Engine,
    storage: &WorkerStorage,
    job: u64,
    body: &[u8],
) -> Result<Bytes> {
    if body.len() > MAX_TASK_BYTES {
        return Err(invalid());
    }
    let root = storage.output_root.as_deref().ok_or_else(invalid)?;
    let Request {
        assignment: a,
        rank,
        output,
    } = serde_json::from_slice(body)?;
    if a.version != 1
        || a.job != job
        || a.nodes == 0
        || a.nodes > u32::MAX as usize
        || a.workers == 0
    {
        return Err(invalid());
    }
    let spec = EdgeKernelSpec::from_json(&a.spec)?;
    let step = spec.tile_nodes;
    if step == 0
        || spec.top_k == 0
        || !spec.edge_attrs.is_empty()
        || spec.direction == tg_backend::EdgeDirectionMode::Undirected
    {
        return Err(invalid());
    }
    let key = a.identity()?;
    let tiles = a.nodes.div_ceil(step);
    let chunks = top_k_range(tiles, a.workers, rank)?;
    let cancel = CancellationToken::default();
    output.verify(root, &key, a.nodes, step)?;
    let file = output.rule_input(root, &a.digest, &cancel)?;
    let rows = step.min(a.nodes);
    let _directory = reserve(tiles.saturating_mul(128).saturating_add(body.len() * 3))?;
    let mut reader = FileReader::try_new(file, None)?;
    if reader.num_batches() != tiles {
        return Err(invalid());
    }
    let fields = reader.schema().fields().len();
    let width = fields.saturating_mul(8);
    let page = rows.saturating_mul(width);
    let _quota = reserve(
        tg_backend::top_k_writer_bytes(rows, spec.top_k)?
            .saturating_add(page.saturating_mul(8))
            .saturating_add(rows.saturating_mul(8)),
    )?;
    let mut read = |index: usize| -> Result<RecordBatch> {
        reader.set_index(index)?;
        let batch = reader.next().ok_or_else(invalid)??;
        if batch.num_rows() != step.min(a.nodes - index * step) {
            return Err(invalid());
        }
        Ok(batch)
    };
    tg_runtime::ensure_builtin_backends()?;
    let op = KernelOp::StreamRuleBlocks;
    let owner = tg_runtime::global_registry().snapshot().resolve_kernel(
        engine,
        op,
        rows.saturating_mul(rows),
        spec.top_k,
    )?;
    let entry = owner.rule_block_entry().ok_or_else(|| {
        tg_backend::unsupported_kernel_op(owner.name(), op, "missing rule page kernel")
    })?;
    let schema = NodeFeatureTable::from_arrow_batches(&[read(chunks.start)?], None)?;
    let inputs = spec.inputs(Some(&schema), None)?;
    let _vm = reserve(inputs.vm_program_bytes())?;
    let kernel = (entry.prepare)(&schema, &spec)?;
    drop(schema);
    let mut heap = TopKHeapWorkspace::new(0, rows, spec.top_k)?;
    let mut order = vec![0; rows];
    let kernel_id = format!("{}:{}", owner.name(), entry.identity);
    // Rebind the live lease on each retry. Only semantic inputs and ownership
    // survive restarts, including the ordered projected schema in the IPC digest.
    let checkpoints = output
        .checkpoint_labels()
        .map(|labels| {
            let mut id = Fingerprint::new("tg/flight/rule-pages/committed-rows/v1");
            id.bytes(a.digest.as_bytes());
            id.bytes(a.spec.as_bytes());
            id.bytes(kernel_id.as_bytes());
            id.bytes(labels.as_bytes());
            id.number(a.nodes as u64);
            id.number(a.workers as u64);
            id.number(rank as u64);
            tg_runtime::TopKCheckpoints::open(root, id, a.nodes, step, spec.top_k)
        })
        .transpose()?;
    let mut checkpoint_hits = 0;
    let partition = output.write(root, chunks, &cancel, |index| {
        if let Some(store) = &checkpoints
            && let Some(tile) = store.load(index)?
        {
            checkpoint_hits += 1;
            return Ok(tile);
        }
        let source = read(index)?;
        heap.reset((index * step) as u32, source.num_rows())?;
        for i in 0..tiles {
            let target = if i == index { source.clone() } else { read(i)? };
            let count = target.num_rows();
            let order = &mut order[..count];
            let right = NodeFeatureTable::from_arrow_batches(std::slice::from_ref(&target), None)?;
            (entry.index)(&right, &spec, order)?;
            drop(right);
            let columns = NodeFeatureTable::from_arrow_batches(&[source.clone(), target], None)?;
            kernel(
                RuleBlockPair {
                    columns: &columns,
                    target_start: i * step,
                    order,
                },
                &mut heap,
                &cancel,
            )?;
        }
        let tile = heap.finish_tile()?;
        if let Some(store) = &checkpoints {
            cancel.check()?;
            store.publish(index, &tile)?;
        }
        Ok(tile)
    })?;
    let receipt = Completion {
        snapshot: key,
        kernel: kernel_id,
        partition,
        checkpoint_hits,
    };
    Ok(Payload::admit(serde_json::to_vec(&receipt)?.into())?.into_bytes())
}
