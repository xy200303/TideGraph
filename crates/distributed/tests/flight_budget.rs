//! Isolated binary. The process quota is intentionally tiny and shared by
//! all the embedded workers and clients in this test.
#![cfg(feature = "flight")]

use arrow_flight::{FlightData, FlightDescriptor};
use bytes::Bytes;
use futures_util::{StreamExt, stream};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tg_backend::Engine;
use tg_core::{Error, Resource, process_budget};
use tg_distributed::{
    ClusterOptions, WORKER_EXCHANGE_CMD, WorkerServer, WorkerState, connect_cluster_with_options,
    encode_exchange_meta, protocol::worker_exchange,
};

fn ping(first: bool) -> FlightData {
    FlightData {
        flight_descriptor: first.then(|| FlightDescriptor::new_cmd(WORKER_EXCHANGE_CMD.to_vec())),
        app_metadata: Bytes::copy_from_slice(&encode_exchange_meta(1, 1)),
        ..Default::default()
    }
}

#[test]
fn slow_consumer_disconnect_and_remote_refusal() -> Result<(), Box<dyn std::error::Error>> {
    let budget = process_budget();
    let used = || budget.usage(Resource::Flight).map(|u| u.reserved_bytes);
    let worker = Arc::new(WorkerState::new(Engine::Cpu, None));
    budget.set_limit(Resource::Flight, Some(3))?;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(async {
        let read = Arc::new(AtomicUsize::new(0));
        let count = read.clone();
        let input = stream::iter([Ok(ping(true)), Ok(ping(false))]).inspect(move |_| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        let mut paused = worker_exchange(worker.clone(), input);
        assert_eq!(read.load(Ordering::Relaxed), 0);
        let reply = paused.next().await.ok_or("missing ping")??;
        let view = reply.data_body.slice(1..);
        drop(reply);
        tokio::task::yield_now().await;
        assert_eq!(read.load(Ordering::Relaxed), 1);
        assert_eq!(used()?, 3);
        let mut competing = worker_exchange(worker.clone(), stream::iter([Ok(ping(true))]));
        let status = competing
            .next()
            .await
            .ok_or("missing denial")?
            .err()
            .ok_or("overcommitted")?;
        assert_eq!(status.code(), tonic::Code::ResourceExhausted);
        assert!(competing.next().await.is_none());
        worker.dispatch_frame(8, 1, Bytes::new())?;
        drop(paused);
        assert_eq!(read.load(Ordering::Relaxed), 1);
        assert_eq!(used()?, 3);
        drop(view);
        assert_eq!(used()?, 0);

        // Cancel while waiting for the second frame of a partition.
        let mut schema = ping(true);
        schema.app_metadata = Bytes::copy_from_slice(&encode_exchange_meta(44, 9));
        schema.data_header = Bytes::from_static(b"abc");
        let input = stream::iter([Ok(schema)]).chain(stream::pending());
        let mut interrupted = worker_exchange(worker.clone(), input);
        assert!(futures_util::poll!(interrupted.next()).is_pending());
        assert_eq!(used()?, 3);
        drop(interrupted);
        assert_eq!(used()?, 0);
        Ok::<(), Box<dyn std::error::Error>>(())
    })?;
    let auth = Some("flight-budget-test".to_owned());
    let server = WorkerServer::spawn_with_token("127.0.0.1:0", Engine::Cpu, auth.clone())?;
    let cluster = connect_cluster_with_options(ClusterOptions {
        peers: vec![server.local_addr().to_string()],
        auth_token: auth,
        ..Default::default()
    })?;
    budget.set_limit(Resource::Flight, Some(64))?;
    cluster.ping_all()?;
    let count = server.stats().messages_sent;
    budget.set_limit(Resource::Flight, Some(2))?;
    assert!(matches!(
        cluster.ping_all(),
        Err(Error::BudgetExceeded {
            resource: Resource::Flight,
            requested_bytes: 3,
            available_bytes: Some(2),
            ..
        })
    ));
    assert_eq!(server.stats().messages_sent, count + 1);
    assert_eq!(used()?, 0);
    budget.set_limit(Resource::Flight, Some(64))?;
    cluster.ping_all()?;
    assert_eq!(used()?, 0);
    Ok(())
}
