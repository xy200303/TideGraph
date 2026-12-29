//! One Flight schema and one RecordBatch per range. List children keep their
//! native widths even when outgoing and incoming edge counts differ.
use super::*;
use crate::protocol::lists::{self, column, list};
use arrow_array::{Float32Array, Int64Array, RecordBatch, UInt32Array};
use arrow_schema::{DataType, Schema};
use serde::{Deserialize, Serialize};
use tg_core::artifact::Fingerprint;

pub(super) const MAX_HEADER_BYTES: usize = 8192;
const KEY: &str = "tg.partition";
const COLUMNS: [(&str, DataType); 9] = [
    ("out_indptr", DataType::Int64),
    ("out_indices", DataType::UInt32),
    ("out_weights", DataType::Float32),
    ("local_out_weight_sums", DataType::Float32),
    ("in_indptr", DataType::Int64),
    ("in_local_or_mirror_srcs", DataType::UInt32),
    ("in_raw_weights", DataType::Float32),
    ("in_norm_weights", DataType::Float32),
    ("mirror_gids", DataType::UInt32),
];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    version: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    snapshot: Option<String>,
    job: u64,
    rank: usize,
    world_size: usize,
    global_num_nodes: usize,
    start_node: usize,
    num_local_nodes: usize,
}

fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(format!("Flight partition: {reason}"))
}

fn schema(identity: &Identity) -> Result<Schema> {
    let metadata = serde_json::to_string(identity).map_err(|_| invalid("identity"))?;
    Ok(lists::schema(&COLUMNS, KEY, metadata))
}

pub(super) fn encode(job: u64, s: GraphPartitionShard) -> Result<(FlightData, FlightData)> {
    s.validate_shape()?;
    let schema = schema(&Identity {
        version: 2,
        snapshot: s.snapshot.clone(),
        job,
        rank: s.rank,
        world_size: s.world_size,
        global_num_nodes: s.global_num_nodes,
        start_node: s.start_node,
        num_local_nodes: s.num_local_nodes,
    })?;
    // Per column there are two validity buffers, a two-element list
    // indptr and padding to 64 bytes on each of the four buffers.
    let raw = s.data_bytes();
    let bound = raw
        .saturating_add(raw.div_ceil(32))
        .saturating_add(COLUMNS.len() * 4 * 64);
    let mut headers = None;
    let body = Payload::prepare(bound, || {
        let columns = vec![
            list(Arc::new(Int64Array::from(s.out_indptr)))?,
            list(Arc::new(UInt32Array::from(s.out_indices)))?,
            list(Arc::new(Float32Array::from(s.out_weights)))?,
            list(Arc::new(Float32Array::from(s.local_out_weight_sums)))?,
            list(Arc::new(Int64Array::from(s.in_indptr)))?,
            list(Arc::new(UInt32Array::from(s.in_local_or_mirror_srcs)))?,
            list(Arc::new(Float32Array::from(s.in_raw_weights)))?,
            list(Arc::new(Float32Array::from(s.in_norm_weights)))?,
            list(Arc::new(UInt32Array::from(s.mirror_gids)))?,
        ];
        let batch = RecordBatch::try_new(Arc::new(schema.clone()), columns)?;
        let [mut first, mut second]: [FlightData; 2] =
            arrow_flight::utils::batches_to_flight_data(&schema, vec![batch])?
                .try_into()
                .map_err(|_| invalid("expected two frames"))?;
        first.data_header = admit_header(first.data_header)?;
        second.data_header = admit_header(second.data_header)?;
        let data = std::mem::take(&mut second.data_body);
        headers = Some((first, second));
        Ok(data)
    })?;
    let (first, mut second) = headers.ok_or_else(|| invalid("missing frames"))?;
    second.data_body = body.into_bytes();
    Ok((first, second))
}

pub(super) fn admit_header(bytes: Bytes) -> Result<Bytes> {
    if bytes.is_empty() || bytes.len() > MAX_HEADER_BYTES {
        return Err(invalid("bad IPC header length"));
    }
    Ok(Payload::admit(bytes)?.into_bytes())
}

fn read_schema(header: &Bytes, job: u64) -> Result<(Identity, Schema)> {
    let msg = arrow_ipc::root_as_message(header).map_err(|_| invalid("schema header"))?;
    let metadata = msg
        .header_as_schema()
        .and_then(|s| s.custom_metadata())
        .filter(|m| m.len() == 1)
        .ok_or_else(|| invalid("metadata"))?;
    let pair = metadata.get(0);
    let text = pair
        .value()
        .filter(|_| pair.key() == Some(KEY))
        .ok_or_else(|| invalid("identity"))?;
    let id: Identity = serde_json::from_str(text).map_err(|_| invalid("malformed identity"))?;
    if id.version != 2
        || id.job != job
        || id
            .snapshot
            .as_ref()
            .is_some_and(|key| !super::summary::valid_key(key))
    {
        return Err(invalid("wrong version or job"));
    }
    // Only the canonical v2 schema is supported. Never infer arbitrary
    // nested data types from the remote schema.
    let schema = schema(&id)?;
    let expected = FlightData::from(arrow_flight::SchemaAsIpc::new(&schema, &Default::default()));
    if *header != expected.data_header {
        return Err(invalid("schema mismatch"));
    }
    Ok((id, schema))
}

fn decode(id: Identity, schema: Schema, header: &[u8], body: Bytes) -> Result<GraphPartitionShard> {
    let batch = lists::decode(&COLUMNS, schema, header, body)?;
    let shard = GraphPartitionShard {
        rank: id.rank,
        world_size: id.world_size,
        global_num_nodes: id.global_num_nodes,
        start_node: id.start_node,
        num_local_nodes: id.num_local_nodes,
        out_indptr: column::<Int64Array>(&batch, 0)?.values().to_vec(),
        out_indices: column::<UInt32Array>(&batch, 1)?.values().to_vec(),
        out_weights: column::<Float32Array>(&batch, 2)?.values().to_vec(),
        local_out_weight_sums: column::<Float32Array>(&batch, 3)?.values().to_vec(),
        in_indptr: column::<Int64Array>(&batch, 4)?.values().to_vec(),
        in_local_or_mirror_srcs: column::<UInt32Array>(&batch, 5)?.values().to_vec(),
        in_raw_weights: column::<Float32Array>(&batch, 6)?.values().to_vec(),
        in_norm_weights: column::<Float32Array>(&batch, 7)?.values().to_vec(),
        mirror_gids: column::<UInt32Array>(&batch, 8)?.values().to_vec(),
        snapshot: id.snapshot,
        _resident: None,
        installation: None,
        device_cache: Default::default(),
    };
    drop(batch);
    shard.validate_shape()?;
    let mut ids = shard.mirror_gids.clone();
    ids.sort_unstable();
    if ids.windows(2).any(|p| p[0] == p[1]) {
        return Err(invalid("duplicate mirror"));
    }
    Ok(shard)
}

fn same_job(old: &GraphPartitionShard, digest: &str) -> Result<()> {
    if old.installation.as_ref().is_some_and(|key| key == digest) {
        Ok(())
    } else {
        Err(invalid("job already owns a different partition"))
    }
}

pub(super) fn prepare(
    state: &WorkerState,
    job: u64,
    first: Bytes,
    header: Bytes,
    body: Bytes,
) -> Result<Option<GraphPartitionShard>> {
    let mut fingerprint = Fingerprint::new("tg/flight-partition/v1");
    for bytes in [&first, &header, &body] {
        fingerprint.bytes(bytes);
    }
    let key = fingerprint.finish();
    let poisoned = || Error::Internal("poisoned worker job table".into());
    if let Some(old) = state.jobs.read().map_err(|_| poisoned())?.get(&job) {
        return same_job(old, &key).map(|_| None);
    }
    let (identity, schema) = read_schema(&first, job)?;
    // Reserve one possible alignment copy and the worker-owned arrays.
    let permit = crate::memory::reserve(body.len().saturating_mul(2))?;
    let mut shard = decode(identity, schema, &header, body)?;
    shard._resident = Some(permit.into_resident(shard.data_bytes())?);
    shard.installation = Some(key);
    Ok(Some(shard))
}

// Only the live exchange can publish. Dropping the stream while the decoder
// is running also drops its result, including the host reservation.
pub(super) fn publish(
    state: &WorkerState,
    job: u64,
    prepared: Option<GraphPartitionShard>,
) -> Result<()> {
    let Some(shard) = prepared else {
        return Ok(());
    };
    let key = shard
        .installation
        .as_ref()
        .ok_or_else(|| invalid("missing identity"))?;
    let poisoned = || Error::Internal("poisoned worker job table".into());
    let mut jobs = state.jobs.write().map_err(|_| poisoned())?;
    if let Some(old) = jobs.get(&job) {
        return same_job(old, key);
    }
    jobs.insert(job, Arc::new(shard));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Partitioner, RangePartitioner};
    use tg_core::CsrGraph;

    fn install(
        state: &WorkerState,
        job: u64,
        first: Bytes,
        header: Bytes,
        body: Bytes,
    ) -> Result<()> {
        publish(state, job, prepare(state, job, first, header, body)?)
    }

    fn shard(owner: usize, weight: f32) -> Result<GraphPartitionShard> {
        let graph = CsrGraph::new(3, vec![0, 2, 2, 3], vec![1, 2, 1], vec![2., weight, 0.5])?;
        Ok(RangePartitioner.partition_csr(&graph, 4)?.remove(owner))
    }

    #[test]
    fn standard_reader_and_worker_agree_on_all_columns() -> Result<()> {
        let worker = WorkerState::new(Engine::Cpu, None);
        for rank in 0..4 {
            let job = rank as u64 + 1;
            let (a, b) = encode(job, shard(rank, 3.)?)?;
            let batches = arrow_flight::utils::flight_data_to_batches(&[a.clone(), b.clone()])?;
            assert_eq!(batches.len(), 1);
            let batch = &batches[0];
            assert_eq!((batch.num_rows(), batch.num_columns()), (1, 9));
            for (i, (name, _)) in COLUMNS.iter().enumerate() {
                assert_eq!(batch.schema().field(i).name(), name);
            }
            let source = shard(rank, 3.)?;
            assert_eq!(
                column::<UInt32Array>(batch, 1)?.values().as_ref(),
                source.out_indices
            );
            assert_eq!(
                column::<Float32Array>(batch, 6)?.values().as_ref(),
                source.in_raw_weights
            );
            let send = || {
                install(
                    &worker,
                    job,
                    a.data_header.clone(),
                    b.data_header.clone(),
                    b.data_body.clone(),
                )
            };
            send()?;
            let installed = get_shard(&worker, job)?;
            assert_eq!(
                serde_json::to_vec(&*installed).map_err(|_| invalid("serialize installed"))?,
                serde_json::to_vec(&source).map_err(|_| invalid("serialize expected"))?
            );
            send()?;
            assert!(Arc::ptr_eq(&installed, &get_shard(&worker, job)?));
            let (other, changed) = encode(job, shard(0, 5.)?)?;
            assert!(
                install(
                    &worker,
                    job,
                    other.data_header,
                    changed.data_header,
                    changed.data_body
                )
                .is_err()
            );
            assert!(Arc::ptr_eq(&installed, &get_shard(&worker, job)?));
            worker.dispatch_frame(OP_RELEASE_JOB, job, Bytes::new())?;
            assert!(get_shard(&worker, job).is_err());
        }
        Ok(())
    }

    #[test]
    fn cancelled_installation_drops_decoded_arrays() -> Result<()> {
        let state = WorkerState::new(Engine::Cpu, None);
        let (a, b) = encode(4, shard(0, 2.)?)?;
        let pending = prepare(&state, 4, a.data_header, b.data_header, b.data_body)?;
        assert!(pending.is_some());
        drop(pending);
        assert!(get_shard(&state, 4).is_err());
        Ok(())
    }

    #[test]
    fn invalid_partition_cannot_publish() -> Result<()> {
        let worker = WorkerState::new(Engine::Cpu, None);
        let (a, b) = encode(9, shard(1, 2.)?)?;
        assert!(
            install(
                &worker,
                8,
                a.data_header.clone(),
                b.data_header.clone(),
                b.data_body.clone()
            )
            .is_err()
        );
        assert!(
            install(
                &worker,
                9,
                a.data_header.clone(),
                b.data_header.clone(),
                b.data_body.slice(1..)
            )
            .is_err()
        );
        assert!(
            install(
                &worker,
                9,
                a.data_header.clone(),
                a.data_header,
                b.data_body
            )
            .is_err()
        );
        let mut part = shard(1, 2.)?;
        part.in_local_or_mirror_srcs[0] = u32::MAX;
        assert!(encode(9, part).is_err());
        let mut part = shard(1, 2.)?;
        part.mirror_gids[1] = part.mirror_gids[0];
        let (a, b) = encode(9, part)?;
        assert!(install(&worker, 9, a.data_header, b.data_header, b.data_body).is_err());
        assert!(get_shard(&worker, 8).is_err());
        assert!(get_shard(&worker, 9).is_err());
        Ok(())
    }
}
