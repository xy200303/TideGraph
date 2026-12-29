use super::*;
use crate::{Partitioner, RangePartitioner};
use tg_core::CsrGraph;

fn setup() -> Result<(Vec<GraphPartitionShard>, Vec<Worker>)> {
    // On the second expansion, workers 0 and 1 both update owner 2.
    // The second sender has the better candidate.
    let g = CsrGraph::new(
        6,
        vec![0, 2, 3, 4, 4, 4, 4],
        vec![1, 2, 4, 4],
        vec![1., 1., 7., 1.],
    )?;
    let shards = RangePartitioner.partition_csr(&g, 3)?;
    let spec = Spec {
        job: 42,
        source: 0,
        algorithm: Algorithm::Sssp,
        snapshot: None,
        nodes: 6,
        world: 3,
    };
    let workers = shards
        .iter()
        .map(|s| Worker::local(s, &Engine::Cpu, spec.clone()))
        .collect::<Result<Vec<_>>>()?;
    Ok((shards, workers))
}

#[test]
fn failed_second_sender_is_transactional_and_commits_are_idempotent() -> Result<()> {
    let (shards, w) = setup()?;
    assert!(w[0].produce(&shards[0], 2).is_err());
    assert!(w[2].consume(1, &[], Some(&w)).is_err());
    let first = w[0].produce(&shards[0], 1)?;
    assert_eq!(first, w[0].produce(&shards[0], 1)?);
    w[1].produce(&shards[1], 1)?;
    w[2].produce(&shards[2], 1)?;
    w[0].consume(1, &[], Some(&w))?;
    w[1].consume(1, &first, Some(&w))?;
    w[2].consume(1, &[], Some(&w))?;
    let mut second = w[0].produce(&shards[0], 2)?;
    second.extend(w[1].produce(&shards[1], 2)?);
    w[2].produce(&shards[2], 2)?;
    assert_eq!(second.len(), 2);
    assert!(w[0].gather(1, &first[0], 0).is_err());
    assert!(w[2].consume(2, &second, Some(&w[..1])).is_err());
    assert!(w[2].export(2, 0).is_err());
    let mut wrong = second.clone();
    wrong[1].digest = "a".repeat(64);
    assert!(w[2].consume(2, &wrong, Some(&w)).is_err());
    assert!(
        w[2].consume(2, &[second[0].clone(), second[0].clone()], Some(&w))
            .is_err()
    );
    let report = w[2].consume(2, &second, Some(&w))?;
    assert_eq!(report.active, 1);
    assert_eq!(report.stats.boundary_batches, 2);
    assert_eq!(report, w[2].consume(2, &second, None)?);
    assert!(w[2].consume(2, &wrong, None).is_err());
    assert!(w[2].consume(1, &[], None).is_err());
    assert_eq!(
        w[2].state
            .lock()
            .map_err(|_| invalid("state lock"))?
            .distance[0],
        2f32.to_bits()
    );
    Ok(())
}

#[test]
fn peer_identity_and_content_must_match_the_advertisement() -> Result<()> {
    let (shards, w) = setup()?;
    let notice = w[0].produce(&shards[0], 1)?.remove(0);
    let req = |spec: &Spec, round, page| {
        Request::new(
            spec,
            0,
            round,
            Action::Read {
                notice: notice.clone(),
                page,
            },
        )
    };
    let spec = &w[0].spec;
    let data = w[0].gather(1, &notice, 0)?.encode(&req(spec, 1, 0))?;
    req(spec, 1, 0).decode(data.clone(), 1)?;
    for other in [
        Spec {
            job: 43,
            ..spec.clone()
        },
        Spec {
            algorithm: Algorithm::Bfs,
            ..spec.clone()
        },
        Spec {
            source: 1,
            ..spec.clone()
        },
        Spec {
            snapshot: Some("f".repeat(64)),
            ..spec.clone()
        },
        Spec {
            world: 4,
            ..spec.clone()
        },
    ] {
        assert!(req(&other, 1, 0).decode(data.clone(), 1).is_err());
    }
    assert!(req(spec, 2, 0).decode(data.clone(), 1).is_err());
    assert!(req(spec, 1, 1).decode(data.clone(), 1).is_err());
    assert!(req(spec, 1, 0).decode(data.clone(), 2).is_err());
    assert!(
        req(spec, 1, 0)
            .decode(data.slice(..data.len() - 1), 1)
            .is_err()
    );
    assert!(w[0].gather(1, &notice, 1).is_err());
    w[1].produce(&shards[1], 1)?;
    w[0].outbox
        .write()
        .map_err(|_| invalid("output lock"))?
        .rows
        .last_mut()
        .ok_or_else(|| invalid("missing proposal"))?
        .1 = 3f32.to_bits();
    assert!(w[1].consume(1, &[notice], Some(&w)).is_err());
    assert_eq!(
        w[1].state.lock().map_err(|_| invalid("state lock"))?.round,
        0
    );
    Ok(())
}
