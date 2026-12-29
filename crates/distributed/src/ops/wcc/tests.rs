use super::*;
use crate::{Partitioner, RangePartitioner, protocol::ShardMeta};
use std::sync::Mutex;
use tg_core::CsrGraph;

#[test]
fn retry_only_reads_the_installed_forest_and_checks_page_identity() -> Result<()> {
    let graph = CsrGraph::new(6, vec![0, 1, 2, 2, 2, 3, 4], vec![2, 2, 3, 3], vec![1.; 4])?;
    let shard = RangePartitioner.partition_csr(&graph, 3)?.remove(1);
    let req = Request::new(19, 1);
    let body = req.body()?;
    let page = serve(19, &shard, &Engine::Cpu, &body)?;
    let cached = forest(&shard, &Engine::Cpu)?;
    assert_eq!(cached.leaders.values().as_ref(), &[2, 3, 2, 2, 3, 3]);
    let again = serve(19, &shard, &Engine::Cpu, &body)?;
    assert_eq!(again, page);
    assert!(Arc::ptr_eq(&cached, &forest(&shard, &Engine::Cpu)?));
    assert!(serve(18, &shard, &Engine::Cpu, &body).is_err());
    assert!(serve(19, &shard, &Engine::Cpu, &Request::new(19, 0).body()?).is_err());
    let mut forged = serde_json::to_value(req)?;
    for (name, value) in [("first", 1), ("first", 65536), ("version", 0)] {
        let original = forged[name].take();
        forged[name] = value.into();
        assert!(serve(19, &shard, &Engine::Cpu, &serde_json::to_vec(&forged)?).is_err());
        forged[name] = original;
    }

    let meta = ShardMeta::from_shard(&shard, 19);
    let parents = Mutex::new(singleton(6)?);
    let mut cursor = req;
    let mut expected = None;
    assert!(
        Request::new(20, 1)
            .receive(&meta, &mut expected, page.clone(), &parents)
            .is_err()
    );
    assert!(
        cursor
            .receive(&meta, &mut expected, page.slice(..page.len() - 1), &parents)
            .is_err()
    );
    assert!(
        cursor
            .receive(&meta, &mut Some(3), page.clone(), &parents)
            .is_err()
    );
    assert!(cursor.receive(&meta, &mut expected, page, &parents)?);
    assert_eq!(expected, Some(4));
    assert!(
        cursor
            .receive(&meta, &mut expected, again, &parents)
            .is_err()
    );
    let mut labels = parents.into_inner().map_err(|_| invalid("poisoned"))?;
    tg_backend::wcc::compact(&mut labels, &Default::default())?;
    assert_eq!(labels, [0, 0, 0, 1, 1, 1]);
    let weak = Arc::downgrade(&cached);
    drop(cached);
    drop(shard);
    assert!(weak.upgrade().is_none());
    Ok(())
}

#[test]
fn malformed_worker_links_are_rejected_without_indexing_out_of_range() -> Result<()> {
    let mut labels = singleton(6)?;
    for (leaders, mirrors) in [
        (&[1, 3][..], &[][..]),
        (&[3, 3], &[]),
        (&[2, 2, 4], &[1]),
        (&[2, 2, 2], &[3]),
        (&[2, 2, 2], &[6]),
        (&[2, 2], &[1]),
        (&[2, 2, 2], &[]),
    ] {
        assert!(merge(&mut labels, 2, 2, 0, leaders, mirrors).is_err());
    }
    Ok(())
}
