use super::*;
use crate::partitioner::{Partitioner, RangePartitioner};
use tg_core::CsrGraph;

fn triangle() -> Result<Vec<Worker>> {
    let graph = CsrGraph::new(3, vec![0, 2, 4, 6], vec![1, 2, 0, 2, 0, 1], vec![1.; 6])?;
    RangePartitioner
        .partition_csr(&graph, 3)?
        .iter()
        .map(|s| Worker::local(s, &Engine::Cpu))
        .collect()
}

#[test]
fn a_failed_peer_read_does_not_publish_or_duplicate_contributions() -> Result<()> {
    let workers = triangle()?;
    let w = &workers[0];
    assert!(w.count(Some(&workers)).is_err());
    assert!(w.orient(Some(&workers[..2])).is_err());
    assert!(w.dag.get().is_none());
    let report = w.orient(Some(&workers))?;
    assert_eq!(report, w.orient(None)?);
    assert!(w.count(Some(&workers)).is_err());
    assert!(w.export(false, 0).is_err());
    for other in &workers[1..] {
        other.orient(Some(&workers))?;
    }
    let report = w.count(Some(&workers))?;
    assert_eq!(report, w.count(None)?);
    assert_eq!((report.total, report.increments), (1, 2));
    assert_eq!(w.export(true, 0)?.keys.values().as_ref(), &[1, 2]);
    assert_eq!(w.export(true, 0)?.counts.values().as_ref(), &[1, 1]);
    assert!(w.export(true, 1).is_err());
    assert!(w.gather(1, "unrelated", 0).is_err());
    Ok(())
}

#[test]
fn split_forward_row_counts_both_ends_and_ignores_unrelated_ids() -> Result<()> {
    // Synthetic pre-oriented owner. Realizing these degrees directly would
    // require billions of edges. Only the first and last IDs can intersect.
    let width = PAGE_ROWS + 2;
    let n = width * 2;
    let mut indptr = vec![3; n + 1];
    indptr[0] = 0;
    let graph = CsrGraph::new(
        n,
        indptr,
        vec![width as u32, (width + 1) as u32, (n - 1) as u32],
        vec![1.; 3],
    )?;
    let shards = RangePartitioner.partition_csr(&graph, 2)?;
    let mut workers = shards
        .iter()
        .map(|s| Worker::local(s, &Engine::Cpu))
        .collect::<Result<Vec<_>>>()?;
    let owner = &mut workers[1];
    assert_eq!(owner.cut, 1);
    owner.degrees.fill(width as u32);
    let mut indptr = vec![width - 1; width + 1];
    indptr[0] = 0;
    let rows = Csr {
        indptr: tg_core::Workspace::local().copy(&indptr)?,
        indices: tg_core::Workspace::local().collect(2..=width as u32)?,
    };
    let dag = Dag {
        rows,
        remote_degrees: tg_core::Workspace::local().copy(&[3])?.into_result()?,
        stats: PullStats::default(),
    };
    assert!(owner.dag.set(dag).is_ok());
    let w = &workers[0];
    w.orient(Some(&workers))?;
    let result = w.count(Some(&workers))?;
    assert_eq!(result.total, 2);
    assert_eq!(result.stats.boundary_batches, 3);
    assert_eq!(w.export(true, 0)?.counts.values().as_ref(), &[2, 1, 1]);
    assert_eq!(w.output.get().map(|o| o.counts.len()), Some(width + 3));
    Ok(())
}
