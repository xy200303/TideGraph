use super::*;
use std::{env::VarError, net::TcpListener as Listener, thread};

#[test]
fn control_timeout_requires_milliseconds() -> Result<()> {
    assert_eq!(
        control_timeout(Err(VarError::NotPresent))?,
        Duration::from_secs(15)
    );
    assert_eq!(
        control_timeout(Ok(" 250 ".into()))?,
        Duration::from_millis(250)
    );
    for s in ["", "0", "-1", "5s", "18446744073709551616"] {
        assert!(control_timeout(Ok(s.into())).is_err());
    }
    Ok(())
}

#[test]
fn silent_connection_does_not_wait_for_a_kernel_timeout() -> Result<()> {
    // TCP accepts the SYN, but nobody returns HTTP/2 headers.
    let listener = Listener::bind("127.0.0.1:0")?;
    let mut pool = PeerConnectionPool::new(vec![listener.local_addr()?.to_string()], None)?;
    pool.control_timeout = Duration::from_millis(250);
    let outcome = pool.open_peer_stream(0);
    assert!(
        matches!(outcome,Err(Error::BackendNotAvailable{reason,..}) if reason.contains("connection")&&reason.contains("250 ms"))
    );
    Ok(())
}

#[test]
fn late_ack_cannot_satisfy_a_fresh_request() -> Result<()> {
    let worker = WorkerServer::spawn_with_storage(
        "127.0.0.1:0",
        Engine::Cpu,
        None,
        WorkerStorage::default(),
    )?;
    let pool = PeerConnectionPool::new(vec![worker.local_addr().to_string()], None)?;
    let (tx, rx, calls) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    for op in [OP_PING, OP_RELEASE_JOB] {
        let (cmd_tx, mut commands) = tokio_mpsc::channel(1);
        let stream = FlightPeerStream {
            cmd_tx,
            control_timeout: Duration::from_millis(30),
            _stop: oneshot::channel().0,
        };
        pool.idle_streams[0]
            .lock()
            .map_err(|_| Error::Internal("pool lock".into()))?
            .push(stream);
        let initial = calls.load(Ordering::Relaxed);
        let (done, stop) = std_mpsc::channel();
        thread::scope(|s| {
            let task = s.spawn(move || {
                let Some((code, _, _, reply)) = commands.blocking_recv() else {
                    panic!("missing command")
                };
                assert_eq!(code, op);
                assert!(
                    stop.recv_timeout(Duration::from_secs(3)).is_ok(),
                    "control deadline was not enforced"
                );
                assert!(reply.send(Ok(Bytes::from_static(b"late answer"))).is_err());
            });
            let err = pool.call(0, op, 78, Bytes::new(), &tx, &rx, &calls);
            assert!(done.send(()).is_ok());
            assert!(matches!(err, Err(Error::BackendNotAvailable { .. })));
            assert!(task.join().is_ok());
        });
        assert_eq!(calls.load(Ordering::Relaxed), initial + 1);
        let answer = pool.call(0, OP_PING, 79, Bytes::new(), &tx, &rx, &calls)?;
        assert_eq!(answer.as_ref(), b"cpu");
    }
    assert_eq!(calls.load(Ordering::Relaxed), 4);
    assert_eq!(tx.load(Ordering::Relaxed), 48);
    assert_eq!(rx.load(Ordering::Relaxed), 30);
    Ok(())
}

#[test]
fn long_write_never_inherits_the_probe_timeout() -> Result<()> {
    let (cmd_tx, mut commands) = tokio_mpsc::channel(1);
    let stream = FlightPeerStream {
        cmd_tx,
        control_timeout: Duration::from_millis(5),
        _stop: oneshot::channel().0,
    };
    let (tx, rx, calls) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    thread::scope(|s| -> Result<()> {
        let peer = s.spawn(move || {
            let Some((_, _, _, reply)) = commands.blocking_recv() else {
                panic!("missing request")
            };
            thread::sleep(Duration::from_millis(30));
            assert!(reply.send(Ok(Bytes::from_static(b"receipt"))).is_ok());
        });
        let result = PeerConnectionPool::roundtrip_on_stream(
            &stream,
            OP_TOP_K_WRITE,
            7,
            RequestFrames {
                body: Bytes::new(),
                headers: None,
            },
            &tx,
            &rx,
            &calls,
        )?;
        assert_eq!(result.as_ref(), b"receipt");
        assert!(peer.join().is_ok());
        Ok(())
    })
}
