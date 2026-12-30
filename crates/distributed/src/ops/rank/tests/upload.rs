use super::*;
use bytes::Bytes;

#[test]
fn seed_pages_preserve_duplicate_weight_and_empty_ranges() -> Result<()> {
    let end = batch::PAGE_ROWS as u32;
    let ids = [end, end - 1, 0, end, end - 1];
    let seeds = Seeds::new(&ids, end as usize + 1)?;
    assert_eq!(seeds.weights(0, 1)?, [0.2]);
    assert_eq!(seeds.weights(end as usize - 1, 2)?, [0.4, 0.4]);
    assert_eq!(seeds.weights(end as usize, 1)?, [0.4]);
    assert!(seeds.weights(end as usize + 1, 0)?.is_empty());
    assert!(Seeds::new(&[], 1).is_err());
    assert!(Seeds::new(&[1], 1).is_err());
    Ok(())
}

#[test]
fn pages_are_ordered_replayable_and_invisible_until_complete() -> Result<()> {
    let rows = batch::PAGE_ROWS + 1;
    let graph = CsrGraph::new(rows, vec![0; rows + 1], vec![], vec![])?;
    let shard = Arc::new(RangePartitioner.partition_csr(&graph, 1)?.remove(0));
    let workers = Workers::default();
    let job = 735;
    let send = |round, kind, data| {
        let bytes = batch::encode(&column(job, 0, round, kind), data)?;
        workers.install(job, shard.clone(), &Engine::Cpu, None, &Bytes::from(bytes))
    };
    let command = |round, action| {
        workers.control(
            job,
            &serde_json::to_vec(&Control {
                version: VERSION,
                rank: 0,
                round,
                action,
            })?,
        )
    };
    let read = |round| command(round, Action::Read(Kind::Export(1)));
    let commit = |round| command(round, Action::CommitRestore);
    let prep = Kind::Prepare {
        mode: PullStepMode::PageRank,
        alpha: 0.85,
        personalized: true,
        checkpoint: true,
        owners: Vec::new(),
    };
    assert!(send(0, prep.clone(), vec![1.]).is_err());
    assert!(send(0, prep, vec![])?.is_empty());
    let first = |x| {
        let mut v = vec![0.; batch::PAGE_ROWS];
        v[0] = x;
        v
    };
    assert!(send(0, Kind::Teleport(1), vec![0.5]).is_err());
    assert!(send(0, Kind::Teleport(0), first(0.5))?.is_empty());
    assert!(send(0, Kind::Teleport(0), first(0.5))?.is_empty());
    assert!(send(0, Kind::Teleport(0), first(0.4)).is_err());
    assert!(send(0, Kind::Teleport(1), vec![-0.1]).is_err());
    assert!(send(0, Kind::Teleport(1), vec![]).is_err());
    assert!(send(4, Kind::Restore(0), first(0.4)).is_err());
    assert!(command(1, Action::Step { beta: 1. }).is_err());
    assert!(read(0).is_err());
    let ready = send(0, Kind::Teleport(1), vec![0.5])?;
    assert_eq!(ready, send(0, Kind::Teleport(1), vec![0.5])?);
    let info: Ready = serde_json::from_slice(&ready)?;
    assert_eq!(info.dangling, 1.);
    assert!(info.identity.is_some());
    assert!(read(0).is_ok());
    assert!(send(4, Kind::Restore(1), vec![0.25]).is_err());
    send(4, Kind::Restore(0), first(0.75))?;
    send(4, Kind::Restore(0), first(0.75))?;
    assert!(send(4, Kind::Restore(0), first(0.9)).is_err());
    assert!(send(3, Kind::Restore(1), vec![0.25]).is_err());
    assert!(send(4, Kind::Restore(1), vec![f32::NAN]).is_err());
    assert!(commit(4).is_err());
    assert!(read(4).is_err());
    assert!(command(1, Action::Step { beta: 1. }).is_err());
    send(4, Kind::Restore(1), vec![0.25])?;
    assert!(read(4).is_err());
    assert!(commit(5).is_err());
    assert_eq!(commit(4)?, commit(4)?);
    let last = batch::receive(read(4)?, &column(job, 0, 4, Kind::Export(1)), 1)?;
    assert_eq!(last.value(0), 0.25);
    assert!(send(4, Kind::Restore(1), vec![0.25]).is_err());
    assert!(read(0).is_err());
    command(5, Action::Step { beta: 1. })?;
    assert!(commit(4).is_err());
    workers.release(job)?;
    assert_eq!(Arc::strong_count(&shard), 1);
    Ok(())
}

#[test]
fn empty_round_counters_do_not_inflate_worker_reports() -> Result<()> {
    let traffic = PullStats {
        boundary_batches: 1,
        peer_tx_bytes: 200,
        ..Default::default()
    };
    let report = Report {
        traffic,
        ..Default::default()
    };
    let msg = serde_json::to_value(report)?;
    assert_eq!(
        msg["traffic"],
        serde_json::json!({"boundary_batches":1, "peer_tx_bytes":200})
    );
    assert_eq!(serde_json::from_value::<Report>(msg)?.traffic, traffic);
    Ok(())
}
