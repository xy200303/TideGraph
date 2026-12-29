//! Check the application counters against the exact operation header and
//! column sizes. No Arrow Flight or HTTP transport overhead is assumed.
use super::*;
use crate::{
    ClusterOptions, Partitioner, RangePartitioner,
    ops::propagate::ipc::Inputs,
    ops::propagate::transfer::{Action, Request},
};
use bytes::Bytes;
use tg_backend::{KernelExpr, NodeSide, PropagateSpec};
use tg_core::CsrGraph;

#[test]
fn propagation_payload_counters_exclude_values_and_credentials() -> Result<()> {
    let token = "token-fixture-8e81";
    let marker = 9_321_765_f32;
    let options = ClusterOptions {
        auth_token: Some(token.into()),
        peers: vec!["private-host-6721".into()],
        shared_root: Some("private-mount-0142".into()),
        ..Default::default()
    };
    let worker = WorkerState::new(Engine::Cpu, options.auth_token.clone());
    let job = 44;
    let graph = CsrGraph::from_edges(Some(6), &[(0, 2, 1.), (0, 3, 1.), (5, 3, 1.)], true)?;
    worker.install_local_job(job, RangePartitioner.partition_csr(&graph, 3)?.remove(1))?;
    let spec = PropagateSpec::new(
        vec![marker; 12],
        KernelExpr::CurrentState { side: NodeSide::U },
    )
    .with_channels(2)
    .with_max_iters(1);
    let scope = Scope::new(job, 1, &spec, 6, 3, None);
    assert_eq!(
        worker.dispatch_frame(52, job, Bytes::new())?.0,
        RESP_ERR_INVALID_ARG
    );
    let mut rx = worker.stats().rx_bytes;
    let mut tx = worker.stats().tx_bytes;
    let mut messages = worker.stats().messages_sent;
    let mut call = |op, body: Bytes| -> Result<Bytes> {
        rx += 12 + body.len() as u64;
        let (status, bytes) = worker.dispatch_frame(op, job, body)?;
        assert_eq!(status, RESP_OK);
        tx += 12 + bytes.len() as u64;
        messages += 1;
        let stats = worker.stats();
        assert_eq!(
            (stats.rx_bytes, stats.tx_bytes, stats.messages_sent),
            (rx, tx, messages)
        );
        Ok(bytes)
    };
    let receipt = call(OP_PROPAGATE_LAYOUT, serde_json::to_vec(&scope)?.into())?;
    let mirrors = scope.mirrors(receipt, 2, 2, 6)?;
    assert_eq!(mirrors.ids, [0, 5]);
    let inputs = Inputs {
        spec: &spec,
        out_degrees: &[],
        in_degrees: &[],
        sums: &[],
    };
    call(
        OP_INSTALL_PROPAGATE_JOB,
        inputs
            .encode(scope.clone(), 2, 2, &mirrors.ids, &[])?
            .into_bytes(),
    )?;
    let before = worker.stats();
    let req = Request::new(scope.clone(), 1, Action::Advance);
    let reply = call(OP_PROPAGATE_CONTROL, req.body()?)?;
    let report = req.report(reply.clone())?;
    assert_eq!(report.traffic, Default::default());
    assert_eq!(call(OP_PROPAGATE_CONTROL, req.body()?)?, reply);
    let after = worker.stats();
    assert_eq!(
        after.rx_bytes - before.rx_bytes,
        2 * (12 + req.body()?.len() as u64)
    );
    assert_eq!(
        after.tx_bytes - before.tx_bytes,
        2 * (12 + reply.len() as u64)
    );
    assert_eq!(after.messages_sent - before.messages_sent, 2);
    let export = Request::new(scope, 1, Action::Export(0));
    let data = call(OP_PROPAGATE_CONTROL, export.body()?)?;
    let out = export.decode(data, 4)?;
    assert_eq!(
        out.values().as_ref(),
        [marker, marker, marker * 2., marker * 2.]
    );
    call(OP_RELEASE_JOB, Bytes::new())?;
    assert_eq!(worker.installed_partitions()?, 0);
    assert!(get_propagate_job(&worker, job).is_err());
    let diagnostics = format!(
        "{options:?} {before:?} {after:?} {:?} {:?}",
        worker.stats(),
        worker.top_k_io()
    );
    for private in [token, "private-host-6721", "private-mount-0142", "9321765"] {
        assert!(!diagnostics.contains(private));
    }
    Ok(())
}

#[test]
fn worker_authority_rejects_downgrade_and_hides_input() -> Result<()> {
    for (raw, authority) in [
        ("localhost:0", "localhost:0"),
        ("grpc://worker-01.example:7687", "worker-01.example:7687"),
        ("http://[::1]:9000", "[::1]:9000"),
        ("flight://worker_1:7687", "worker_1:7687"),
        ("tcp://127.0.0.1:7687", "127.0.0.1:7687"),
    ] {
        assert_eq!(normalize_peer_addr(raw)?, authority);
    }
    for raw in [
        "https://hidden-marker:7687",
        "grpcs://hidden-marker:7687",
        "http://user:hidden-marker@localhost:7687",
        "host:7687?token=hidden-marker",
        "host:7687/hidden-marker",
        "hidden-marker:65536",
        "[::1]:7687#hidden-marker",
        "http://http://hidden-marker:7687",
        "http://hidden-marker",
    ] {
        let Err(err) = normalize_peer_addr(raw) else {
            panic!("invalid authority accepted")
        };
        assert!(!format!("{err:?} {err}").contains("hidden-marker"));
    }
    Ok(())
}
