//! One schema and RecordBatch per bounded column page. List children keep their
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

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    version: u16,
    page: usize,
    lengths: [usize; 9],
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

// A page may end in the middle of a hub row. Offsets remain global to
// the partition. The receiver validates the complete CSR and CSC together.
const PAGE_VALUES: usize = 65536;

impl Identity {
    fn pages(&self) -> usize {
        self.lengths
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .div_ceil(PAGE_VALUES)
    }
    fn count(&self, i: usize) -> usize {
        self.lengths[i]
            .saturating_sub(self.page * PAGE_VALUES)
            .min(PAGE_VALUES)
    }
    fn bytes(&self, page_only: bool) -> Result<usize> {
        let mut bytes = 0usize;
        for (i, (_, ty)) in COLUMNS.iter().enumerate() {
            let width = if ty == &DataType::Int64 { 8 } else { 4 };
            let n = if page_only {
                self.count(i)
            } else {
                self.lengths[i]
            };
            bytes = n
                .checked_mul(width)
                .and_then(|v| bytes.checked_add(v))
                .ok_or_else(|| invalid("size overflow"))?;
        }
        Ok(bytes)
    }
}

pub(super) struct Pages {
    id: Identity,
    columns: [arrow_array::ArrayRef; 9],
    _resident: Option<tg_core::Resident>,
}

impl Pages {
    pub fn new(job: u64, s: GraphPartitionShard) -> Result<Self> {
        s.validate_shape()?;
        let columns: [arrow_array::ArrayRef; 9] = [
            Arc::new(Int64Array::from(s.out_indptr)),
            Arc::new(UInt32Array::from(s.out_indices)),
            Arc::new(Float32Array::from(s.out_weights)),
            Arc::new(Float32Array::from(s.local_out_weight_sums)),
            Arc::new(Int64Array::from(s.in_indptr)),
            Arc::new(UInt32Array::from(s.in_local_or_mirror_srcs)),
            Arc::new(Float32Array::from(s.in_raw_weights)),
            Arc::new(Float32Array::from(s.in_norm_weights)),
            Arc::new(UInt32Array::from(s.mirror_gids)),
        ];
        let id = Identity {
            version: 3,
            page: 0,
            lengths: std::array::from_fn(|i| columns[i].len()),
            snapshot: s.snapshot,
            job,
            rank: s.rank,
            world_size: s.world_size,
            global_num_nodes: s.global_num_nodes,
            start_node: s.start_node,
            num_local_nodes: s.num_local_nodes,
        };
        Ok(Self {
            id,
            columns,
            _resident: s._resident,
        })
    }
    pub fn len(&self) -> usize {
        self.id.pages()
    }
    pub fn encode(&self, page: usize) -> Result<(FlightData, FlightData)> {
        if page >= self.len() {
            return Err(invalid("page index"));
        }
        let id = Identity {
            page,
            ..self.id.clone()
        };
        let schema = schema(&id)?;
        let bound = page_bound(&id)?;
        let mut headers = None;
        let body = Payload::prepare(bound, || {
            let columns = self
                .columns
                .iter()
                .enumerate()
                .map(|(i, col)| list(col.slice((page * PAGE_VALUES).min(col.len()), id.count(i))))
                .collect::<Result<Vec<_>>>()?;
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
}

fn page_bound(id: &Identity) -> Result<usize> {
    let raw = id.bytes(true)?;
    Ok(raw + raw.div_ceil(32) + COLUMNS.len() * 4 * 64)
}

#[cfg(test)]
fn encode(job: u64, shard: GraphPartitionShard) -> Result<(FlightData, FlightData)> {
    Pages::new(job, shard)?.encode(0)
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
    if id.version != 3
        || id.page >= id.pages()
        || id.job != job
        || id
            .snapshot
            .as_ref()
            .is_some_and(|key| !super::summary::valid_key(key))
    {
        return Err(invalid("wrong version or job"));
    }
    // Only the canonical v3 schema is supported. Never infer arbitrary
    // nested data types from the remote schema.
    let schema = schema(&id)?;
    let expected = FlightData::from(arrow_flight::SchemaAsIpc::new(&schema, &Default::default()));
    if *header != expected.data_header {
        return Err(invalid("schema mismatch"));
    }
    Ok((id, schema))
}

/// Private to a single exchange. Disconnect or malformed input drops all
/// capacity, including the final shard arrays, without touching worker.jobs.
pub(super) struct Assembly {
    id: Identity,
    shard: GraphPartitionShard,
    fingerprint: Fingerprint,
}

fn empty<T>(count: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(count)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    Ok(data)
}

impl Assembly {
    fn start(id: &Identity) -> Result<Self> {
        let m = id.num_local_nodes;
        let n = id.global_num_nodes;
        let lens = id.lengths;
        if id.page != 0
            || id.world_size == 0
            || id.rank >= id.world_size
            || n > u32::MAX as usize
            || m > n
            || m.checked_add(1) != Some(lens[0])
            || lens[4] != lens[0]
            || lens[3] != m
            || lens[1] != lens[2]
            || lens[5] != lens[6]
            || lens[6] != lens[7]
            || lens[8] > n - m
        {
            return Err(invalid("invalid first page or column sizes"));
        }
        let bytes = id.bytes(false)?;
        let permit = crate::memory::reserve(bytes)?;
        let shard = GraphPartitionShard {
            rank: id.rank,
            world_size: id.world_size,
            global_num_nodes: n,
            start_node: id.start_node,
            num_local_nodes: m,
            out_indptr: empty(lens[0])?,
            out_indices: empty(lens[1])?,
            out_weights: empty(lens[2])?,
            local_out_weight_sums: empty(lens[3])?,
            in_indptr: empty(lens[4])?,
            in_local_or_mirror_srcs: empty(lens[5])?,
            in_raw_weights: empty(lens[6])?,
            in_norm_weights: empty(lens[7])?,
            mirror_gids: empty(lens[8])?,
            snapshot: id.snapshot.clone(),
            _resident: Some(permit.into_resident(bytes)?),
            installation: None,
            device_cache: Default::default(),
        };
        Ok(Self {
            id: id.clone(),
            shard,
            fingerprint: Fingerprint::new("tg/flight-partition/v3"),
        })
    }

    fn append(&mut self, batch: &RecordBatch) -> Result<()> {
        macro_rules! copy_column {
            ($i:literal,$kind:ty,$name:ident) => {{
                let values = column::<$kind>(batch, $i)?.values();
                if values.len() != self.id.count($i) {
                    return Err(invalid("page length mismatch"));
                }
                self.shard.$name.extend_from_slice(values);
            }};
        }
        copy_column!(0, Int64Array, out_indptr);
        copy_column!(1, UInt32Array, out_indices);
        copy_column!(2, Float32Array, out_weights);
        copy_column!(3, Float32Array, local_out_weight_sums);
        copy_column!(4, Int64Array, in_indptr);
        copy_column!(5, UInt32Array, in_local_or_mirror_srcs);
        copy_column!(6, Float32Array, in_raw_weights);
        copy_column!(7, Float32Array, in_norm_weights);
        copy_column!(8, UInt32Array, mirror_gids);
        self.id.page += 1;
        Ok(())
    }
}

fn same_job(old: &GraphPartitionShard, digest: &str) -> Result<()> {
    if old.installation.as_ref().is_some_and(|key| key == digest) {
        Ok(())
    } else {
        Err(invalid("job already owns a different partition"))
    }
}

pub(super) fn prepare(
    pending: &mut Option<Assembly>,
    job: u64,
    first: Bytes,
    header: Bytes,
    body: Bytes,
) -> Result<Option<GraphPartitionShard>> {
    let (id, schema) = read_schema(&first, job)?;
    if body.len() > page_bound(&id)? {
        return Err(invalid("oversized page"));
    }
    let mut partial = match pending.take() {
        Some(partial) if partial.id == id => partial,
        Some(_) => return Err(invalid("unexpected partition page or identity")),
        None => Assembly::start(&id)?,
    };
    for bytes in [&first, &header, &body] {
        partial.fingerprint.bytes(bytes);
    }
    {
        let _alignment = crate::memory::reserve(body.len())?;
        let batch = lists::decode(&COLUMNS, schema, &header, body)?;
        partial.append(&batch)?;
    }
    if partial.id.page < id.pages() {
        *pending = Some(partial);
        return Ok(None);
    }
    let mut shard = partial.shard;
    shard.validate_shape()?;
    let _sorting = crate::memory::reserve(size_of_val(shard.mirror_gids.as_slice()))?;
    let mut ids = empty(shard.mirror_gids.len())?;
    ids.extend_from_slice(&shard.mirror_gids);
    ids.sort_unstable();
    if ids.windows(2).any(|p| p[0] == p[1]) {
        return Err(invalid("duplicate mirror"));
    }
    shard.installation = Some(partial.fingerprint.finish());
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
        publish(state, job, prepare(&mut None, job, first, header, body)?)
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
        let pending = prepare(&mut None, 4, a.data_header, b.data_header, b.data_body)?;
        assert!(pending.is_some());
        drop(pending);
        assert!(get_shard(&state, 4).is_err());
        Ok(())
    }

    #[test]
    fn hub_crosses_pages_and_only_complete_ordered_input_can_publish() -> Result<()> {
        let n = PAGE_VALUES * 2 + 1;
        let graph = CsrGraph::new(2, vec![0, n as i64, n as i64], vec![1; n], vec![0.5; n])?;
        let make = || -> Result<_> { Ok(RangePartitioner.partition_csr(&graph, 1)?.remove(0)) };
        let pages = Pages::new(11, make()?)?;
        assert_eq!(pages.len(), 3);
        let push = |pending: &mut Option<Assembly>, i| {
            let (a, b) = pages.encode(i)?;
            prepare(pending, 11, a.data_header, b.data_header, b.data_body)
        };
        for bad in [0, 2] {
            let mut partial = None;
            assert!(push(&mut partial, 0)?.is_none());
            assert!(push(&mut partial, bad).is_err());
        }
        assert!(push(&mut None, 1).is_err());
        let state = WorkerState::new(Engine::Cpu, None);
        for _ in 0..2 {
            let mut pending = None;
            for i in 0..3 {
                let value = push(&mut pending, i)?;
                assert_eq!(value.is_some(), i == 2);
                publish(&state, 11, value)?;
            }
            assert!(pending.is_none());
            assert!(get_shard(&state, 11)?.same_partition(&make()?));
        }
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
