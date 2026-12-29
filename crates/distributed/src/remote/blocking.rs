//! Synchronous Flight bridge. A current-thread runtime polls the Arrow producer
//! on the calling thread. A failed upload discards the runtime before returning
//! so no pending transport task can call a foreign producer after its lifetime.
use super::{Channel, EditSnapshot, ImportOptions, SpaceClient, deadline};
use std::{
    net::SocketAddr,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};
use tg_core::{Error, ManagedSpaceInfo, RecordBatch, Result};
use tokio::runtime::{Builder, Handle, Runtime};

pub struct BlockingSpaceClient {
    endpoint: SocketAddr,
    token: Option<String>,
    timeout_ms: u64,
    session: Option<Session>,
}

struct Session {
    client: SpaceClient,
    runtime: Runtime,
}

fn outside_runtime() -> Result<()> {
    if Handle::try_current().is_ok() {
        return Err(Error::InvalidArgument(
            "use async SpaceClient inside a Tokio runtime".into(),
        ));
    }
    Ok(())
}

impl Drop for BlockingSpaceClient {
    fn drop(&mut self) {
        // A foreign owner may release an idle client on a Tokio thread.
        if let Some(session) = self.session.take() {
            drop(session.client);
            session.runtime.shutdown_background();
        }
    }
}

enum Write<'a> {
    Mount(&'a str, &'a ImportOptions),
    Remove(&'a EditSnapshot, i64, Option<usize>),
}

impl BlockingSpaceClient {
    /// Connect to an explicit IP:port over plaintext HTTP/2. For protected
    /// transports use a local tunnel or the asynchronous caller-owned channel.
    pub fn connect(address: &str, token: Option<&str>, timeout_ms: u64) -> Result<Self> {
        let endpoint = address
            .parse::<SocketAddr>()
            .map_err(|_| Error::InvalidArgument("expected a Flight IP:port".into()))?;
        if endpoint.port() == 0 || timeout_ms == 0 {
            return Err(Error::InvalidArgument("zero Flight port or timeout".into()));
        }
        super::validate_token(token)?;
        let mut client = Self {
            endpoint,
            token: token.map(str::to_owned),
            timeout_ms,
            session: None,
        };
        client.session = Some(client.take_session()?);
        Ok(client)
    }

    fn take_session(&mut self) -> Result<Session> {
        outside_runtime()?;
        if let Some(session) = self.session.take() {
            return Ok(session);
        }
        let runtime = Builder::new_current_thread().enable_all().build()?;
        let channel =
            runtime.block_on(deadline(Duration::from_millis(self.timeout_ms), async {
                Channel::from_shared(format!("http://{}", self.endpoint))
                    .map_err(|_| Error::InvalidArgument("invalid Flight address".into()))?
                    .connect()
                    .await
                    .map_err(|_| Error::Runtime("Flight connection failed".into()))
            }))?;
        let client = SpaceClient::new(channel, self.token.as_deref(), self.timeout_ms)?;
        Ok(Session { client, runtime })
    }

    pub fn edit_snapshot(&mut self, space: &str) -> Result<EditSnapshot> {
        let mut session = self.take_session()?;
        let result = session
            .runtime
            .block_on(session.client.edit_snapshot(space));
        self.session = Some(session);
        result
    }

    pub fn import_arrow(
        &mut self,
        name: &str,
        pages: impl Iterator<Item = Result<RecordBatch>> + Send + 'static,
        expected_rows: usize,
        options: &ImportOptions,
    ) -> Result<ManagedSpaceInfo> {
        self.upload(Write::Mount(name, options), pages, expected_rows)
    }

    pub fn remove_edges_by_id(
        &mut self,
        parent: &EditSnapshot,
        pages: impl Iterator<Item = Result<RecordBatch>> + Send + 'static,
        expected_rows: usize,
        seq_id: i64,
        host_limit_bytes: Option<usize>,
    ) -> Result<ManagedSpaceInfo> {
        self.upload(
            Write::Remove(parent, seq_id, host_limit_bytes),
            pages,
            expected_rows,
        )
    }

    fn upload(
        &mut self,
        write: Write<'_>,
        mut pages: impl Iterator<Item = Result<RecordBatch>> + Send + 'static,
        expected_rows: usize,
    ) -> Result<ManagedSpaceInfo> {
        let mut session = self.take_session()?;
        // Flight transport errors can mask an earlier producer failure.
        // Store only the terminal status, never a copy of the input pages.
        let completion = Arc::new(OnceLock::new());
        let end = Arc::clone(&completion);
        let started = Instant::now();
        let timeout = Duration::from_millis(self.timeout_ms);
        let input = futures_util::stream::iter(std::iter::from_fn(move || {
            // A synchronous producer cannot be preempted. Check again after
            // every call, including EOF, before authorizing the final frame.
            let page = pages.next();
            if started.elapsed() >= timeout {
                let _ = end.set(Err(Error::Runtime(
                    "Flight producer deadline exceeded".into(),
                )));
                return Some(Err(Error::Cancelled));
            }
            match page {
                Some(Ok(batch)) => Some(Ok(batch)),
                Some(Err(error)) => {
                    let _ = end.set(Err(error));
                    Some(Err(Error::Cancelled))
                }
                None => {
                    let _ = end.set(Ok(()));
                    None
                }
            }
        }));
        let result = session.runtime.block_on(async {
            match write {
                Write::Mount(name, options) => {
                    session
                        .client
                        .import_arrow(name, input, expected_rows, options)
                        .await
                }
                Write::Remove(parent, seq, cap) => {
                    session
                        .client
                        .remove_edges_by_id(parent, input, expected_rows, seq, cap)
                        .await
                }
            }
        });
        if result.is_ok() && Arc::strong_count(&completion) == 1 {
            self.session = Some(session);
        } else {
            drop(session);
        }
        let terminal = Arc::try_unwrap(completion)
            .map_err(|_| Error::Internal("Flight retained an input producer".into()))?
            .into_inner();
        match terminal {
            Some(Err(error)) => Err(error),
            None if result.is_ok() => Err(Error::Runtime("premature Flight receipt".into())),
            _ => result,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_parameters_before_connecting_and_redacts_values() {
        for (addr, token, timeout_ms) in [
            ("https://private@example.org", None, 1000),
            ("localhost:7687", None, 1000),
            ("127.0.0.1:0", None, 1000),
            ("[::1]:7687", Some("private\nvalue"), 1000),
            ("[::1]:7687", Some(""), 1000),
            ("[::1]:7687", None, 0),
        ] {
            let Err(Error::InvalidArgument(message)) =
                BlockingSpaceClient::connect(addr, token, timeout_ms)
            else {
                panic!("bad input should fail before opening the channel");
            };
            assert!(!message.contains("private"));
        }
    }

    #[test]
    fn nested_runtime_rejected_before_io() -> Result<()> {
        let runtime = Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            assert!(matches!(
                BlockingSpaceClient::connect("127.0.0.1:1", None, 1000),
                Err(Error::InvalidArgument(message)) if message.contains("async SpaceClient")
            ));
        });
        Ok(())
    }
}
