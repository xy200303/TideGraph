//! Explicit access to a remote graph space, independent of worker registration.
//! The caller configures the tonic channel and Tokio runtime. A cloned channel
//! shares the connection. No retry is safe after an ambiguous write outcome.
mod blocking;
pub use blocking::BlockingSpaceClient;
pub mod command;
pub use command::EditSnapshot;
pub use tonic::transport::Channel;

use arrow_array::RecordBatch;
use arrow_flight::{
    Action, FlightClient, FlightDescriptor, encode::FlightDataEncoderBuilder, error::FlightError,
};
use futures_core::Stream;
use futures_util::{StreamExt, TryStreamExt};
use serde::Serialize;
use std::{future::Future, time::Duration};
use tg_core::{Error, LoadMode, ManagedSpaceInfo, Result};

/// Service-side options only. Local filesystem paths never cross the wire.
#[derive(Debug, Clone, Serialize)]
pub struct ImportOptions {
    pub mode: LoadMode,
    pub directed: bool,
    pub seq_id: i64,
    pub src_col: String,
    pub dst_col: String,
    pub weight_col: Option<String>,
    pub timestamp_col: Option<String>,
    pub edge_type_col: Option<String>,
    pub edge_seq_id_col: Option<String>,
    pub num_nodes_hint: Option<usize>,
    pub retain_extra_properties: bool,
    pub chunk_nodes: Option<usize>,
    pub host_limit_bytes: Option<usize>,
    pub scratch_limit_bytes: Option<usize>,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            mode: LoadMode::Auto,
            directed: true,
            seq_id: 0,
            src_col: "src".into(),
            dst_col: "dst".into(),
            weight_col: None,
            timestamp_col: None,
            edge_type_col: None,
            edge_seq_id_col: None,
            num_nodes_hint: None,
            retain_extra_properties: true,
            chunk_nodes: None,
            host_limit_bytes: None,
            scratch_limit_bytes: None,
        }
    }
}

/// A business Flight channel. Credentials are never included in diagnostics.
pub struct SpaceClient {
    flight: FlightClient,
    timeout: Duration,
}

fn failure(err: FlightError) -> Error {
    match err {
        FlightError::Arrow(e) => Error::Arrow(e),
        FlightError::Tonic(s) => match s.code() {
            tonic::Code::Cancelled => Error::Cancelled,
            tonic::Code::InvalidArgument => Error::InvalidArgument(s.message().to_owned()),
            code => Error::Runtime(format!("Flight {code:?}: {}", s.message())),
        },
        other => Error::Runtime(other.to_string()),
    }
}

/// Validate a graph space before taking ownership of an input stream.
pub fn validate_space_id(name: &str) -> Result<()> {
    if name.is_empty() || name.trim() != name {
        return Err(Error::InvalidArgument("invalid space ID".into()));
    }
    Ok(())
}

async fn deadline<T>(limit: Duration, future: impl Future<Output = Result<T>>) -> Result<T> {
    tokio::time::timeout(limit, future).await.map_err(|_| {
        Error::Runtime("Flight deadline exceeded. Verify write status before retrying".into())
    })?
}

fn validate_token(token: Option<&str>) -> Result<()> {
    if token.is_some_and(|s| s.is_empty() || !s.bytes().all(|b| b.is_ascii_graphic())) {
        return Err(Error::InvalidArgument("invalid Flight token".into()));
    }
    Ok(())
}

impl EditSnapshot {
    /// A batch may not have been acquired yet. Reject stale edits before
    /// acquiring it, then check the exact row count at upload time.
    pub fn validate_removal(&self, seq_id: i64, expected_rows: Option<usize>) -> Result<()> {
        validate_space_id(&self.space_id)?;
        if expected_rows == Some(0) || seq_id <= self.applied_seq {
            return Err(Error::InvalidArgument("empty or stale edge removal".into()));
        }
        Ok(())
    }
}

impl SpaceClient {
    /// Use a caller-configured channel. Only a business bearer token is accepted.
    pub fn new(channel: Channel, token: Option<&str>, timeout_ms: u64) -> Result<Self> {
        if timeout_ms == 0 {
            return Err(Error::InvalidArgument("zero Flight deadline".into()));
        }
        validate_token(token)?;
        let mut flight = FlightClient::new(channel);
        if let Some(token) = token {
            let mut value = tonic::metadata::MetadataValue::try_from(format!("Bearer {token}"))
                .map_err(|_| Error::InvalidArgument("invalid Flight token".into()))?;
            value.set_sensitive(true);
            flight.metadata_mut().insert("authorization", value);
        }
        Ok(Self {
            flight,
            timeout: Duration::from_millis(timeout_ms),
        })
    }

    /// The revision is invalidated by any write, remount, compaction or wake.
    pub async fn edit_snapshot(&mut self, space_id: &str) -> Result<EditSnapshot> {
        validate_space_id(space_id)?;
        let body = serde_json::to_vec(&command::Inspect {
            version: command::VERSION,
            space_id: space_id.into(),
        })?;
        deadline(self.timeout, async {
            let action = Action::new(command::EDIT_SNAPSHOT, body);
            let mut replies = self.flight.do_action(action).await.map_err(failure)?;
            let body = replies
                .try_next()
                .await
                .map_err(failure)?
                .ok_or_else(|| Error::Runtime("missing edit snapshot".into()))?;
            let parent: EditSnapshot = serde_json::from_slice(&body)?;
            if replies.try_next().await.map_err(failure)?.is_some()
                || parent.space_id != space_id
                || parent.revision.len() != 64
                || !parent.revision.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return Err(Error::Runtime("invalid edit snapshot".into()));
            }
            Ok(parent)
        })
        .await
    }

    /// Mount or replace from a fallible stream. Empty graphs need a zero-row
    /// batch with a schema. expected_rows counts rows before mirror expansion.
    pub async fn import_arrow(
        &mut self,
        name: &str,
        pages: impl Stream<Item = Result<RecordBatch>> + Send + 'static,
        expected_rows: usize,
        options: &ImportOptions,
    ) -> Result<ManagedSpaceInfo> {
        #[derive(Serialize)]
        struct Mount<'a> {
            name: &'a str,
            expected_rows: usize,
            #[serde(flatten)]
            options: &'a ImportOptions,
        }
        let cmd = serde_json::to_vec(&Mount {
            name,
            expected_rows,
            options,
        })?;
        self.upload(
            name,
            pages,
            expected_rows,
            cmd,
            options.seq_id,
            options.directed,
        )
        .await
    }

    /// Send only the three identity columns. An invalid parent requires new
    /// ID resolution, even when the sequence number has not changed.
    pub async fn remove_edges_by_id(
        &mut self,
        parent: &EditSnapshot,
        pages: impl Stream<Item = Result<RecordBatch>> + Send + 'static,
        expected_rows: usize,
        seq_id: i64,
        host_limit_bytes: Option<usize>,
    ) -> Result<ManagedSpaceInfo> {
        parent.validate_removal(seq_id, Some(expected_rows))?;
        let cmd = serde_json::to_vec(&command::Removal {
            op: command::REMOVE_EDGES.into(),
            version: command::VERSION,
            space_id: parent.space_id.clone(),
            parent_revision: parent.revision.clone(),
            expected_rows,
            seq_id,
            host_limit_bytes,
        })?;
        self.upload(
            &parent.space_id,
            pages,
            expected_rows,
            cmd,
            seq_id,
            parent.directed,
        )
        .await
    }

    async fn upload(
        &mut self,
        name: &str,
        pages: impl Stream<Item = Result<RecordBatch>> + Send + 'static,
        expected_rows: usize,
        cmd: Vec<u8>,
        seq_id: i64,
        directed: bool,
    ) -> Result<ManagedSpaceInfo> {
        validate_space_id(name)?;
        deadline(self.timeout, async {
            let descriptor = FlightDescriptor::new_cmd(cmd);
            let pages = checked_pages(pages, expected_rows);
            let frames = if expected_rows == 0 {
                // The standard size splitter produces no slices for empty
                // batches. Send the validated batch explicitly so a truncated
                // schema-only stream still cannot mount an empty graph.
                let page = Box::pin(pages)
                    .try_next()
                    .await
                    .map_err(failure)?
                    .ok_or_else(|| Error::InvalidArgument("missing empty batch".into()))?;
                let mut frames =
                    arrow_flight::utils::batches_to_flight_data(&page.schema(), vec![page])?;
                let schema = frames
                    .first_mut()
                    .ok_or_else(|| Error::Runtime("missing Flight schema".into()))?;
                schema.flight_descriptor = Some(descriptor);
                futures_util::stream::iter(frames.into_iter().map(Ok)).boxed()
            } else {
                FlightDataEncoderBuilder::new()
                    .with_flight_descriptor(Some(descriptor))
                    .build(pages)
                    .boxed()
            };
            let mut replies = self.flight.do_put(frames).await.map_err(failure)?;
            let receipt = replies
                .try_next()
                .await
                .map_err(failure)?
                .ok_or_else(|| Error::Runtime("missing DoPut receipt".into()))?;
            let info: ManagedSpaceInfo = serde_json::from_slice(&receipt.app_metadata)?;
            if replies.try_next().await.map_err(failure)?.is_some()
                || info.space_id != name
                || info.applied_seq != seq_id
                || info.directed != directed
            {
                return Err(Error::Runtime("unexpected DoPut receipt".into()));
            }
            Ok(info)
        })
        .await
    }
}

// A producer error may look like a clean transport EOF to the other end.
// Withhold the last page until the producer confirms completion, including
// for an empty graph. Previously sent rows cannot satisfy expected_rows.
fn checked_pages(
    pages: impl Stream<Item = Result<RecordBatch>> + Send + 'static,
    expected_rows: usize,
) -> impl Stream<Item = std::result::Result<RecordBatch, FlightError>> + Send {
    use futures_util::stream::try_unfold;
    let state = (Box::pin(pages), expected_rows, None, false);
    try_unfold(
        state,
        |(mut pages, mut remaining, mut schema, done)| async move {
            if done {
                return Ok(None);
            }
            let mut last = None;
            while let Some(page) = pages.next().await {
                let page = page.map_err(|e| FlightError::from_external_error(Box::new(e)))?;
                if schema.get_or_insert_with(|| page.schema()) != page.schema_ref() {
                    return Err(FlightError::protocol("Arrow page schema changed"));
                }
                remaining = remaining.checked_sub(page.num_rows()).ok_or_else(|| {
                    FlightError::protocol("Arrow page count exceeds expected_rows")
                })?;
                if page.num_rows() == 0 && (remaining != 0 || last.is_some()) {
                    continue;
                }
                if remaining != 0 {
                    return Ok(Some((page, (pages, remaining, schema, false))));
                }
                last = Some(page);
            }
            if remaining != 0 || last.is_none() {
                return Err(FlightError::protocol(
                    "Arrow input ended before its final page",
                ));
            }
            Ok(last.map(|page| (page, (pages, 0, schema, true))))
        },
    )
}
