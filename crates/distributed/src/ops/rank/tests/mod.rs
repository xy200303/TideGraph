mod upload;
use super::*;
use crate::{Partitioner, RangePartitioner};
use std::sync::Arc;
use tg_backend::Engine;
use tg_core::CsrGraph;

fn column(job: u64, rank: usize, round: u32, kind: Kind) -> Column {
    Column {
        version: VERSION,
        job,
        rank,
        round,
        kind,
    }
}

#[test]
fn replay_preserves_generations_and_slots() -> Result<()> {
    // Owner 0 has two outgoing references into the same destination.
    let graph = CsrGraph::new(4, vec![0, 2, 3, 3, 3], vec![2, 3, 2], vec![1.; 3])?;
    let mut parts = RangePartitioner.partition_csr(&graph, 2)?;
    let routes = routes::Routes::new(&parts[0])?;
    let mirror = routes::Routes::new(&parts[1])?;
    let outgoing = &routes.outgoing[&1];
    assert_eq!(outgoing.indices, [0, 1]);
    assert_eq!(mirror.incoming[0].digest, outgoing.digest);
    let shard = Arc::new(parts.remove(0));
    let workers = Workers::default();
    let job = 9;
    let prepare = |alpha| {
        batch::encode(
            &column(
                job,
                0,
                0,
                Kind::Prepare {
                    mode: PullStepMode::PageRank,
                    alpha,
                    personalized: false,
                    checkpoint: false,
                    owners: vec![],
                },
            ),
            vec![],
        )
    };
    let start = |payload: &[u8]| {
        workers.install(
            job,
            Arc::clone(&shard),
            &Engine::Cpu,
            None,
            &bytes::Bytes::copy_from_slice(payload),
        )
    };
    let data = prepare(0.85)?;
    assert_eq!(start(&data)?, start(&data)?);
    assert!(start(&prepare(0.42)?).is_err());
    let request = |round, action| {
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
    let step = |round, beta| request(round, Action::Step { beta });
    let boundary = |slots: String| Kind::Boundary {
        destination: 1,
        slots,
        page: 0,
    };
    let fetch = |round| request(round, Action::Read(boundary(outgoing.digest.clone())));
    let initial = fetch(0)?;
    for page in [1, usize::MAX] {
        let outside = Kind::Boundary {
            destination: 1,
            slots: outgoing.digest.clone(),
            page,
        };
        assert!(request(0, Action::Read(outside)).is_err());
        assert!(request(0, Action::Read(Kind::Export(page))).is_err());
    }
    assert!(fetch(1).is_err());
    assert!(request(0, Action::Read(boundary("wrong".to_owned()))).is_err());
    assert!(step(2, 0.2).is_err());
    let first = step(1, 0.2)?;
    assert_eq!(step(1, 0.2)?, first);
    assert!(step(1, 0.21).is_err());
    assert!(start(&data).is_err());
    assert_eq!(fetch(0)?, initial);
    let current = fetch(1)?;
    assert_ne!(current, initial);
    let values = batch::receive(
        current.clone(),
        &column(job, 0, 1, boundary(outgoing.digest.clone())),
        2,
    )?;
    assert_eq!(values.values().as_ref(), &[0.2, 0.2]);
    for wrong in [
        column(job + 1, 0, 1, boundary(outgoing.digest.clone())),
        column(job, 0, 2, boundary(outgoing.digest.clone())),
        column(job, 0, 1, Kind::Export(0)),
        column(
            job,
            0,
            1,
            Kind::Boundary {
                destination: 1,
                slots: outgoing.digest.clone(),
                page: 1,
            },
        ),
    ] {
        assert!(batch::receive(current.clone(), &wrong, 2).is_err());
    }
    step(2, 0.1)?;
    assert!(fetch(0).is_err());
    assert_eq!(fetch(1)?, current);
    assert!(step(1, 0.2).is_err());
    workers.release(job)?;
    assert!(fetch(2).is_err());
    assert_eq!(Arc::strong_count(&shard), 1);
    Ok(())
}

#[test]
fn failed_kernel_cannot_serve_overwritten_scores() -> Result<()> {
    let graph = CsrGraph::new(1, vec![0, 1], vec![0], vec![1.])?;
    let mut parts = RangePartitioner.partition_csr(&graph, 1)?;
    assert!(
        inproc(
            &std::sync::Mutex::default(),
            &parts,
            &Engine::Cpu,
            PullStepMode::Katz,
            None,
            f32::MAX,
            2.,
            2,
            0.
        )
        .is_err()
    );
    let shard = Arc::new(parts.remove(0));
    let workers = Workers::default();
    let job = 67;
    let prepare = batch::encode(
        &column(
            job,
            0,
            0,
            Kind::Prepare {
                mode: PullStepMode::Katz,
                alpha: f32::MAX,
                personalized: false,
                checkpoint: false,
                owners: vec![],
            },
        ),
        vec![],
    )?;
    workers.install(job, shard, &Engine::Cpu, None, &prepare.into())?;
    let control = |round, action| {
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
    let step = |round| control(round, Action::Step { beta: 2. });
    step(1)?;
    control(1, Action::Read(Kind::Export(0)))?;
    assert!(step(2).is_err());
    assert!(step(1).is_err());
    assert!(control(1, Action::Read(Kind::Export(0))).is_err());
    workers.release(job)
}

#[test]
fn reject_unconfigured_peer_and_invalid_arrow() -> Result<()> {
    let peers = PeerSet::configured();
    assert!(peers.check("127.0.0.1:0").is_err());
    assert!(peers.check("0.0.0.0:7687").is_err());
    assert!(peers.check("unregistered.invalid:7687").is_err());
    assert_eq!(batch::page_range(0, 0)?, 0..0);
    assert!(batch::page_range(0, 1).is_err());
    assert!(batch::page_range(batch::PAGE_ROWS, 1).is_err());
    assert!(batch::page_range(usize::MAX, usize::MAX).is_err());
    let col = column(5, 2, 1, Kind::Export(0));
    assert!(batch::receive(vec![0; 65545].into(), &col, 2).is_err());
    let bytes = batch::encode(&col, vec![1., 0.])?;
    assert!(batch::receive(bytes.clone().into(), &col, 3).is_err());
    let record = 8
        + u32::from_le_bytes(bytes[4..8].try_into().map_err(|_| invalid("test prefix"))?) as usize;
    for start in [0, record] {
        let mut malformed = bytes.clone();
        malformed[start + 4..start + 8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(batch::receive(malformed.into(), &col, 2).is_err());
    }
    let mut duplicate = bytes[..bytes.len() - 8].to_vec();
    duplicate.extend_from_slice(&bytes[record..]);
    assert!(batch::receive(duplicate.into(), &col, 2).is_err());
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(batch::receive(trailing.into(), &col, 2).is_err());
    for n in [0, 1, 7, bytes.len() / 2, bytes.len() - 8, bytes.len() - 1] {
        assert!(batch::receive(bytes[..n].to_vec().into(), &col, 2).is_err());
    }
    let invalid = batch::encode(&col, vec![f32::NAN])?;
    assert!(batch::receive(invalid.into(), &col, 1).is_err());
    Ok(())
}

#[test]
fn score_page_and_large_checkpoint_include_validity_bitmap() -> Result<()> {
    let col = column(1, 0, 2, Kind::Export(0));
    for size in [0, 1, batch::PAGE_ROWS - 1, batch::PAGE_ROWS] {
        let encoded = batch::encode_flight(&col, vec![0.5; size])?.into_bytes();
        assert!(encoded.len() <= batch::max_encoded_bytes(size));
        assert_eq!(batch::receive(encoded, &col, size)?.len(), size);
    }
    assert!(batch::check_size(usize::MAX).is_err());
    assert!(batch::check_size(batch::PAGE_ROWS + 1).is_err());
    let rows = (1 << 19) + 1;
    let base = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let key = "b".repeat(64);
    let cp = checkpoint::Checkpoint::new(&base, key.clone(), rows, 1)?;
    cp.save(3, |page| Ok(vec![0.75; page.rows].into()))?;
    let path = base.join(format!("tg-{key}/scores.arrow"));
    let mut batches = arrow_ipc::reader::FileReader::try_new(std::fs::File::open(&path)?, None)?;
    let lens = batches
        .by_ref()
        .map(|batch| batch.map(|b| b.num_rows()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert_eq!(lens.len(), 9);
    assert_eq!(lens[8], 1);
    assert!(lens[..8].iter().all(|&n| n == batch::PAGE_ROWS));
    drop(batches);
    // A failed gather must not replace the last complete checkpoint.
    let interrupted = cp.save(4, |page| {
        if page.index == 8 {
            return Err(tg_core::Error::Cancelled);
        }
        Ok(vec![0.25; page.rows].into())
    });
    assert!(matches!(interrupted, Err(tg_core::Error::Cancelled)));
    let mut read = 0;
    let round = cp.load(5, |round, page, values| {
        assert_eq!(
            (round, page.rank, page.index),
            (3, 0, read / batch::PAGE_ROWS)
        );
        assert!(values.values().iter().all(|&v| v == 0.75));
        read += values.len();
        Ok(())
    })?;
    assert_eq!((round, read), (Some(3), rows));
    let mut damaged = std::fs::read(&path)?;
    let end = damaged.len();
    damaged[end - 10..end - 6].copy_from_slice(&i32::MAX.to_le_bytes());
    std::fs::write(path, damaged)?;
    assert!(
        cp.load(4, |_, _, _| panic!("invalid footer exposed a page"))
            .is_err()
    );
    cp.clear()?;
    drop(cp);
    std::fs::remove_dir_all(&base)?;
    Ok(())
}

#[test]
fn checkpoint_rejects_valid_ipc_with_changed_score_and_keeps_other_files() -> Result<()> {
    let base = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let key = "a".repeat(64);
    let snapshot = checkpoint::Checkpoint::new(&base, key.clone(), 2, 3)?;
    assert!(checkpoint::Checkpoint::new(&base, key.clone(), 2, 3).is_err());
    snapshot.save(2, |page| {
        Ok([0.2, 0.8][page.rank..page.rank + page.rows].to_vec().into())
    })?;
    assert_eq!(snapshot.page_count(), 3);
    assert!(
        snapshot
            .load(2, |_, _, _| panic!("unexpected restore"))
            .is_ok_and(|r| r.is_none())
    );
    let mut received = Vec::new();
    assert_eq!(
        snapshot.load(3, |_, p, _| {
            received.push(p.rows);
            Ok(())
        })?,
        Some(2)
    );
    assert_eq!(received, [1, 1, 0]);
    let dir = base.join(format!("tg-{key}"));
    let file = dir.join("scores.arrow");
    let mut bytes = std::fs::read(&file)?;
    let index = bytes
        .windows(4)
        .position(|w| w == 0.8f32.to_le_bytes())
        .ok_or_else(|| invalid("test score missing"))?;
    bytes[index..index + 4].copy_from_slice(&0.9f32.to_le_bytes());
    std::fs::write(&file, bytes)?;
    let mut consumed = 0;
    let err = snapshot
        .load(3, |_, _, _| {
            consumed += 1;
            Ok(())
        })
        .err()
        .ok_or_else(|| invalid("damaged digest accepted"))?;
    assert!(err.to_string().contains("checksum mismatch"));
    assert_eq!(consumed, 3);
    let other = dir.join("caller");
    std::fs::write(&other, "untouched")?;
    snapshot.clear()?;
    assert_eq!(std::fs::read_to_string(&other)?, "untouched");
    drop(snapshot);
    std::fs::remove_dir_all(&base)?;
    Ok(())
}

#[cfg(feature = "flight")]
#[test]
fn missing_owner_retries_without_publishing_partial_generation() -> Result<()> {
    use crate::WorkerServer;
    use crate::protocol::{OP_PULL_COLUMN, OP_RELEASE_JOB, PeerConnectionPool};
    use std::sync::atomic::AtomicU64;

    // Only the owner of vertex 0 can provide the value consumed by vertex 1.
    let graph = CsrGraph::new(2, vec![0, 1, 1], vec![1], vec![1.])?;
    let mut parts = RangePartitioner.partition_csr(&graph, 2)?;
    let job = 91;
    let token = "test-pull-retry";
    let source = WorkerServer::spawn_with_token("127.0.0.1:0", Engine::Cpu, Some(token.into()))?;
    let addr = source.local_addr().to_string();
    let pool = PeerConnectionPool::new(vec![addr.clone()], Some(token.into()))?;
    let send = |op, data: Vec<u8>| {
        pool.call(
            0,
            op,
            job,
            data.into(),
            &AtomicU64::new(0),
            &AtomicU64::new(0),
            &AtomicU64::new(0),
        )
    };
    pool.install_shard(
        0,
        job,
        parts.remove(0),
        &AtomicU64::new(0),
        &AtomicU64::new(0),
        &AtomicU64::new(0),
    )?;
    let prepare = |rank, owners| {
        batch::encode(
            &column(
                job,
                rank,
                0,
                Kind::Prepare {
                    mode: PullStepMode::PageRank,
                    alpha: 0.5,
                    personalized: false,
                    checkpoint: false,
                    owners,
                },
            ),
            vec![],
        )
    };
    let target = Workers::default();
    target.install(
        job,
        Arc::new(parts.remove(0)),
        &Engine::Cpu,
        Some(token),
        &prepare(1, vec![(0, addr)])?.into(),
    )?;
    let request = |round, action| {
        target.control(
            job,
            &serde_json::to_vec(&Control {
                version: VERSION,
                rank: 1,
                round,
                action,
            })?,
        )
    };
    let read = |round| request(round, Action::Read(Kind::Export(0)));
    let step = || request(1, Action::Step { beta: 0.375 });

    let initial = read(0)?;
    let before = source.stats();
    assert!(step().is_err());
    assert!(source.stats().rx_bytes > before.rx_bytes);
    assert!(read(1).is_err());
    assert_eq!(read(0)?, initial);

    // The same request can now complete. A replay must not fetch the owner twice.
    send(OP_PULL_COLUMN, prepare(0, vec![])?)?;
    let report = step()?;
    let completed = source.stats();
    assert_eq!(step()?, report);
    assert_eq!(source.stats().rx_bytes, completed.rx_bytes);
    let scores = batch::receive(read(1)?, &column(job, 1, 1, Kind::Export(0)), 1)?;
    assert_eq!(scores.value(0), 0.625);
    target.release(job)?;
    send(OP_RELEASE_JOB, vec![])?;
    Ok(())
}

// Block reads between the two HITS phases, even when a request is replayed.
#[test]
fn hits_only_exports_normalized_pairs_and_rejects_wrong_phase() -> Result<()> {
    let graph = CsrGraph::new(2, vec![0, 1, 1], vec![1], vec![2.])?;
    let shard = Arc::new(RangePartitioner.partition_csr(&graph, 1)?.remove(0));
    let workers = Workers::default();
    let job = 77;
    let setup = batch::encode(
        &column(
            job,
            0,
            0,
            Kind::PrepareHits {
                owners: vec![],
                hub_owners: vec![],
            },
        ),
        vec![],
    )?;
    workers.install(job, shard, &Engine::Cpu, None, &setup.into())?;
    let call = |round, action| {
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
    let step = |round| call(round, Action::Step { beta: 0. });
    let scale = |round, inverse| call(round, Action::ScaleHits { inverse });
    let fetch = |round, kind: Kind| {
        let bytes = call(round, Action::Read(kind.clone()))?;
        batch::receive(bytes, &column(job, 0, round, kind), 2)
    };
    assert!(fetch(0, Kind::Export(0)).is_err());
    assert!(call(1, Action::Step { beta: 0.5 }).is_err());
    let first = step(1)?;
    assert_eq!(first, step(1)?);
    assert!(step(2).is_err());
    assert!(call(1, Action::Normalize { norm: 1. }).is_err());
    let inverse = std::f32::consts::FRAC_1_SQRT_2;
    let diff = scale(1, inverse)?;
    assert_eq!(diff, scale(1, inverse)?);
    assert!((serde_json::from_slice::<f64>(&diff)? - 1.).abs() < 1e-6);
    assert!(scale(1, 0.1).is_err());
    assert!(fetch(1, Kind::Authorities(0)).is_err());
    assert!(fetch(1, Kind::Export(0)).is_err());
    step(2)?;
    assert!(scale(1, inverse).is_err());
    assert!(fetch(2, Kind::Export(0)).is_err());
    assert!(fetch(2, Kind::Authorities(0)).is_err());
    scale(2, 0.5)?;
    let h = fetch(2, Kind::Export(0))?;
    let a = fetch(2, Kind::Authorities(0))?;
    assert!((h.value(0) - 1.).abs() < 1e-6 && h.value(1) == 0.);
    assert!(a.value(0) == 0. && (a.value(1) - 1.).abs() < 1e-6);
    workers.release(job)
}
