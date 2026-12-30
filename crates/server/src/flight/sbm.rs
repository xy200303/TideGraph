#![allow(clippy::result_large_err)]
//! The READ-authorized business exchange is separate from worker supersteps.
//! Only labels cross the network on input. Bind them to the exact snapshot
//! advertised by DoGet, even if the space was replaced at the same watermark.
use super::{BoxFlightStream, TideGraphFlightService};
use crate::auth::VerifiedPrincipal;
use crate::context::CancelOnDrop;
use crate::error::tg_err_to_status;
use arrow_array::{Array, Int64Array, RecordBatch, StringArray, UInt32Array, UInt64Array};
use arrow_flight::{
    FlightData, FlightDescriptor, decode::FlightRecordBatchStream,
    encode::FlightDataEncoderBuilder, error::FlightError,
};
use arrow_schema::{DataType, Field, Schema};
use futures_util::{StreamExt, stream};
use serde::Deserialize;
use std::{collections::HashMap, sync::Arc};
use tg_core::{CancellationToken, ResourceBudget, ResultBuffer, artifact::Fingerprint};
use tg_runtime::{Graph, SbmFitOptions, SbmFitResult, SbmMethod};
use tonic::{Status, Streaming};

use crate::flight::statistics::STATISTICS_VERSION;
const INPUT_ROWS: usize = 65_536;
const OUTPUT_ROWS: usize = 16_384;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ticket {
    graph: String,
    op: String,
    version: u16,
    #[serde(default)]
    min_required_seq: i64,
}

pub(super) fn check_ticket(raw: &[u8]) -> Result<(), Status> {
    let ticket: Ticket = serde_json::from_slice(raw)
        .map_err(|e| Status::invalid_argument(format!("invalid snapshot ticket: {e}")))?;
    if ticket.op != "sbm_snapshot"
        || ticket.version != STATISTICS_VERSION
        || ticket.graph.is_empty()
        || ticket.graph.trim() != ticket.graph
        || ticket.min_required_seq < 0
    {
        return Err(Status::invalid_argument(
            "expected sbm_snapshot and a valid graph and watermark",
        ));
    }
    Ok(())
}

fn identity(
    graph: &Graph,
    name: &str,
    seq: i64,
    cancel: &CancellationToken,
) -> Result<String, Status> {
    let mut hash = Fingerprint::new("tg/flight-sbm/v1");
    hash.bytes(name.as_bytes());
    hash.bytes(&seq.to_le_bytes());
    hash.bytes(
        graph
            .snapshot_fingerprint(cancel)
            .map_err(tg_err_to_status)?
            .as_bytes(),
    );
    Ok(hash.finish())
}

pub(super) async fn describe(
    svc: TideGraphFlightService,
    name: String,
    minimum: i64,
) -> Result<RecordBatch, Status> {
    let cancel = CancellationToken::default();
    let _guard = CancelOnDrop(cancel.clone());
    let (nodes, seq, digest) = tokio::task::spawn_blocking(move || {
        let (graph, seq) = svc.query_snapshot(&name, minimum, true)?;
        let digest = identity(&graph, &name, seq, &cancel)?;
        Ok::<_, Status>((graph.num_nodes(), seq, digest))
    })
    .await
    .map_err(|e| Status::internal(e.to_string()))??;
    let schema = Schema::new(vec![
        Field::new("num_nodes", DataType::UInt64, false),
        Field::new("applied_seq", DataType::Int64, false),
        Field::new("snapshot_id", DataType::Utf8, false),
    ]);
    RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(UInt64Array::from(vec![nodes as u64])),
            Arc::new(Int64Array::from(vec![seq])),
            Arc::new(StringArray::from(vec![digest])),
        ],
    )
    .map_err(|e| Status::internal(e.to_string()))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fit {
    version: u16,
    op: String,
    graph: String,
    num_nodes: usize,
    applied_seq: i64,
    snapshot_id: String,
    group_count: u32,
    method: SbmMethod,
    engine: Option<String>,
}

impl Fit {
    fn parse(desc: &FlightDescriptor, principal: &VerifiedPrincipal) -> Result<Self, Status> {
        if desc.cmd.len() > 16 * 1024 || *desc != FlightDescriptor::new_cmd(desc.cmd.clone()) {
            return Err(Status::invalid_argument(
                "expected a bounded SBM command descriptor",
            ));
        }
        let fit: Self = serde_json::from_slice(&desc.cmd)
            .map_err(|e| Status::invalid_argument(format!("invalid SBM request: {e}")))?;
        if !principal.allows_space(&fit.graph) {
            return Err(Status::permission_denied(
                "not authorized for requested space",
            ));
        }
        if fit.version != STATISTICS_VERSION
            || fit.op != "sbm_fit"
            || fit.group_count == 0
            || fit.graph.is_empty()
            || fit.graph.trim() != fit.graph
            || fit.snapshot_id.len() != 64
            || !fit.snapshot_id.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(Status::invalid_argument("invalid SBM request"));
        }
        Ok(fit)
    }

    fn bind(
        &self,
        svc: &TideGraphFlightService,
        cancel: &CancellationToken,
    ) -> Result<Graph, Status> {
        // Do not advance a space using a client-provided sequence. A change
        // after acquisition is harmless because the graph owns its snapshot.
        let (graph, seq) = svc.query_snapshot(&self.graph, 0, true)?;
        if graph.num_nodes() != self.num_nodes
            || seq != self.applied_seq
            || identity(&graph, &self.graph, seq, cancel)? != self.snapshot_id
        {
            return Err(Status::failed_precondition(
                "SBM graph or node mapping changed",
            ));
        }
        Ok(graph)
    }
}

fn validate_schema(schema: &Schema) -> Result<(), Status> {
    if schema.fields().len() != 2
        || ["node_id", "group_id"].iter().enumerate().any(|(i, name)| {
            let f = schema.field(i);
            f.name() != *name || f.data_type() != &DataType::UInt32
        })
    {
        return Err(Status::invalid_argument(
            "expected node_id, group_id as UInt32",
        ));
    }
    Ok(())
}

fn append(
    labels: &mut [u32],
    start: usize,
    batch: &RecordBatch,
    groups: u32,
) -> Result<usize, Status> {
    validate_schema(batch.schema().as_ref())?;
    let rows = batch.num_rows();
    if rows == 0 || rows > INPUT_ROWS || rows > labels.len().saturating_sub(start) {
        return Err(Status::invalid_argument("invalid SBM label page size"));
    }
    let column = |i| {
        batch
            .column(i)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .filter(|a| a.null_count() == 0)
            .ok_or_else(|| Status::invalid_argument("missing SBM node or group"))
    };
    let ids = column(0)?;
    let values = column(1)?;
    if ids
        .values()
        .iter()
        .enumerate()
        .any(|(i, &id)| id as usize != start + i)
        || values.values().iter().any(|&g| g >= groups)
    {
        return Err(Status::invalid_argument(
            "unordered SBM nodes or group out of range",
        ));
    }
    labels[start..start + rows].copy_from_slice(values.values());
    Ok(start + rows)
}

async fn read_labels(
    first: FlightData,
    descriptor: FlightDescriptor,
    counters: Arc<super::worker_metrics::Traffic>,
    stream: Streaming<FlightData>,
    mut labels: ResultBuffer<u32>,
    groups: u32,
) -> Result<ResultBuffer<u32>, Status> {
    // PyArrow sends a command-only frame and repeats its descriptor on the
    // schema. Allow that exact echo only on the immediately following frame.
    let mut expected = first.data_header.is_empty().then_some(descriptor);
    let first = (!first.data_header.is_empty()).then_some(Ok(first));
    let frames = stream::iter(first).chain(stream.map(move |message| {
        let mut frame = message.map_err(FlightError::Tonic)?;
        counters.receive(&frame);
        let echo = expected.take();
        if let Some(desc) = frame.flight_descriptor.take()
            && (Some(desc) != echo || frame.data_header.is_empty() || !frame.data_body.is_empty())
        {
            return Err(FlightError::Tonic(Status::invalid_argument(
                "mismatched or misplaced SBM descriptor",
            )));
        }
        Ok(frame)
    }));
    let mut reader = FlightRecordBatchStream::new_from_flight_data(frames);
    let mut start = 0;
    while let Some(next) = reader.next().await {
        let batch =
            next.map_err(|e| Status::invalid_argument(format!("invalid SBM stream: {e}")))?;
        start = append(&mut labels, start, &batch, groups)?;
    }
    validate_schema(
        reader
            .schema()
            .ok_or_else(|| Status::invalid_argument("missing label schema"))?,
    )?;
    if start != labels.len() {
        return Err(Status::invalid_argument("incomplete SBM labels"));
    }
    Ok(labels)
}

pub(super) async fn exchange(
    svc: TideGraphFlightService,
    principal: VerifiedPrincipal,
    mut stream: Streaming<FlightData>,
) -> Result<BoxFlightStream<FlightData>, Status> {
    let mut first = stream
        .message()
        .await?
        .ok_or_else(|| Status::invalid_argument("missing SBM exchange"))?;
    let counters = Arc::clone(&svc.flight_counters.sbm);
    counters.receive(&first);
    let desc = first
        .flight_descriptor
        .take()
        .ok_or_else(|| Status::invalid_argument("missing SBM descriptor"))?;
    if !first.data_body.is_empty() || !first.app_metadata.is_empty() {
        return Err(Status::invalid_argument(
            "unexpected payload on SBM descriptor",
        ));
    }
    let request = Fit::parse(&desc, &principal)?;
    let mut options = SbmFitOptions::new(request.method);
    options.engine = Some(svc.resolve_ticket_engine(request.engine.as_deref())?);
    let _guard = CancelOnDrop(options.cancellation.clone());
    let cancel = options.cancellation.clone();
    let (graph, request, labels) = tokio::task::spawn_blocking(move || {
        let graph = request.bind(&svc, &cancel)?;
        let labels = graph
            .resource_budget()
            .allocate_output::<u32>(graph.num_nodes())
            .map_err(tg_err_to_status)?;
        Ok::<_, Status>((graph, request, labels))
    })
    .await
    .map_err(|e| Status::internal(e.to_string()))??;
    let labels = read_labels(first, desc, counters, stream, labels, request.group_count).await?;
    tokio::task::spawn_blocking(move || {
        let groups = graph
            .sbm_groups(&labels, request.group_count as usize)
            .map_err(tg_err_to_status)?;
        let fit = graph.sbm_fit(&groups, options).map_err(tg_err_to_status)?;
        output(fit, graph.resource_budget().clone(), request)
    })
    .await
    .map_err(|e| Status::internal(e.to_string()))?
}

fn output(
    fit: SbmFitResult,
    budget: Arc<ResourceBudget>,
    request: Fit,
) -> Result<BoxFlightStream<FlightData>, Status> {
    let metadata = HashMap::from([
        ("statistics_version".into(), STATISTICS_VERSION.to_string()),
        ("op".into(), "sbm_fit".into()),
        ("graph".into(), request.graph),
        ("snapshot_id".into(), request.snapshot_id),
        ("applied_seq".into(), request.applied_seq.to_string()),
        ("num_nodes".into(), request.num_nodes.to_string()),
        ("group_count".into(), request.group_count.to_string()),
        ("possible_dyads".into(), fit.possible_dyads.to_string()),
        ("observed_edges".into(), fit.observed_edges.to_string()),
        (
            "execution".into(),
            serde_json::to_string(&fit.execution).map_err(|e| Status::internal(e.to_string()))?,
        ),
    ]);
    // Size of the right group on every row permits one homogeneous table,
    // including empty groups. Clients read the diagonal for the K sizes.
    let total = fit.pairs.len();
    let pages = stream::iter((0..total).step_by(OUTPUT_ROWS)).map(move |start| {
        let end = total.min(start + OUTPUT_ROWS);
        let batch = fit.pair_batch(start..end).map_err(tg_err_to_status)?;
        let mut sizes = budget
            .allocate_output::<u64>(end - start)
            .map_err(tg_err_to_status)?;
        for (size, pair) in sizes.iter_mut().zip(&fit.pairs[start..end]) {
            *size = fit.group_sizes[pair.right as usize];
        }
        let mut fields: Vec<Field> = batch
            .schema()
            .fields()
            .iter()
            .map(|f| (**f).clone())
            .collect();
        fields.push(Field::new("right_size", DataType::UInt64, false));
        let schema = Arc::new(Schema::new(fields).with_metadata(metadata.clone()));
        let mut columns = batch.columns().to_vec();
        columns.push(Arc::new(sizes.into_arrow()));
        RecordBatch::try_new(schema, columns).map_err(FlightError::from)
    });
    let frames = FlightDataEncoderBuilder::new()
        .build(pages)
        .map(|r| r.map_err(Status::from));
    Ok(Box::pin(frames))
}
