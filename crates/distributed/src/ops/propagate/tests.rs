use super::*;
use crate::{
    Partitioner, RangePartitioner,
    ops::rank::{PeerSet, Routes},
};
use ipc::{Inputs, Scope};
use std::sync::Arc;
use tg_backend::{BinaryOp, KernelExpr as E, NodeFeatureTable, NodeSide::U};
use tg_core::{BipartiteFeatureSet, CsrGraph};
use transfer::{Action, Request};

#[test]
fn propagation_install_and_retry_are_bound_to_order_and_round() -> Result<()> {
    let graph = CsrGraph::from_edges(Some(6), &[(0, 2, 1.), (2, 3, 1.), (5, 3, 1.)], true)?;
    let shard = Arc::new(RangePartitioner.partition_csr(&graph, 3)?.remove(1));
    let spec = PropagateSpec::new(vec![1., 2., 3., 4., 5., 6.], E::CurrentState { side: U })
        .with_max_iters(1);
    let scope = || Scope::new(9, 1, &spec, 6, 3, None);
    let job = LocalPropagateJob::prepare(scope(), shard.clone())?;
    assert!(
        scope()
            .mirrors(scope().receipt(&[])?, 2, 2, 6)?
            .ids
            .is_empty()
    );
    let receipt = job.receipt(&scope(), &shard)?;
    let ids = scope().mirrors(receipt.clone(), 2, 2, 6)?;
    assert_eq!(ids.ids, [0, 5]);
    assert!(
        Scope::new(8, 1, &spec, 6, 3, None)
            .mirrors(receipt, 2, 2, 6)
            .is_err()
    );
    for invalid in [&[1, 1], &[2, 4], &[1, 6]] {
        assert!(scope().mirrors(scope().receipt(invalid)?, 2, 2, 6).is_err());
    }
    let inputs = Inputs {
        spec: &spec,
        out_degrees: &[],
        in_degrees: &[],
        sums: &[],
    };
    let page = inputs.encode(scope(), 2, 2, &ids.ids, &[])?.into_bytes();
    let peers = PeerSet::configured();
    let install = |page| job.install(&Engine::Cpu, &peers, None, page);
    assert!(install(inputs.encode(scope(), 2, 2, &[5, 0], &[])?.into_bytes()).is_err());
    assert!(install(page.slice(..page.len() - 1)).is_err());
    let req = |i| Request::new(scope(), i, Action::Advance);
    assert!(job.control(&req(1).body()?).is_err());
    install(page.clone())?;
    let export = Request::new(scope(), 1, Action::Export(0));
    assert!(job.control(&req(0).body()?).is_err());
    assert!(job.control(&req(2).body()?).is_err());
    assert!(job.control(&export.body()?).is_err());
    let first = job.control(&req(1).body()?)?;
    let report = req(1).report(first.clone())?;
    assert_eq!(report.residual()?, 7.);
    assert_eq!(report.traffic, Default::default());
    install(page.clone())?;
    assert_eq!(first, job.control(&req(1).body()?)?);
    assert!(install(page.slice(1..)).is_err());
    let data = job.control(&export.body()?)?;
    assert_eq!(export.decode(data.clone(), 2)?.values().as_ref(), [1., 9.]);
    assert!(export.decode(data.clone(), 3).is_err());
    assert!(export.decode(data.slice(1..), 2).is_err());
    assert!(
        Request::new(scope(), 1, Action::Export(1))
            .decode(data, 2)
            .is_err()
    );
    assert!(job.control(&req(2).body()?).is_err());
    Ok(())
}

#[test]
fn propagation_peer_serves_only_the_two_published_generations() -> Result<()> {
    let graph = CsrGraph::from_edges(Some(4), &[(0, 0, 1.), (0, 3, 1.)], true)?;
    let shard = Arc::new(RangePartitioner.partition_csr(&graph, 2)?.remove(0));
    let spec = PropagateSpec::new(
        vec![1., 2., 3., 4.],
        E::binary(
            BinaryOp::Add,
            E::CurrentState { side: U },
            E::CurrentState { side: U },
        ),
    )
    .with_max_iters(4);
    let scope = || Scope::new(17, 0, &spec, 4, 2, None);
    let job = LocalPropagateJob::prepare(scope(), shard.clone())?;
    let page = Inputs {
        spec: &spec,
        out_degrees: &[],
        in_degrees: &[],
        sums: &[],
    }
    .encode(scope(), 0, 2, &[], &[])?
    .into_bytes();
    job.install(&Engine::Cpu, &PeerSet::configured(), None, page)?;
    let digest = Routes::propagation(&shard, spec.direction, &[], &[], &[])?.outgoing[&1]
        .digest
        .clone();
    let read = |r, digest: &str, page| -> Result<f32> {
        let req = Request::new(
            scope(),
            r,
            Action::Boundary {
                destination: 1,
                digest: digest.into(),
                page,
            },
        );
        Ok(req.decode(job.control(&req.body()?)?, 1)?.value(0))
    };
    let advance = |round| job.control(&Request::new(scope(), round, Action::Advance).body()?);
    assert!(read(1, &digest, 0).is_err());
    advance(1)?;
    assert!(read(0, &digest, 0).is_err());
    assert!(read(1, "wrong", 0).is_err());
    assert!(read(1, &digest, 1).is_err());
    assert_eq!(read(1, &digest, 0)?, 2.);
    advance(2)?;
    assert_eq!(read(1, &digest, 0)?, 2.);
    assert_eq!(read(2, &digest, 0)?, 4.);
    assert!(advance(1).is_err());
    assert!(advance(4).is_err());
    advance(3)?;
    assert!(read(1, &digest, 0).is_err());
    assert_eq!(read(2, &digest, 0)?, 4.);
    assert_eq!(read(3, &digest, 0)?, 8.);
    Ok(())
}

#[test]
fn propagation_subscriptions_cover_active_predicates_but_not_updates() -> Result<()> {
    use tg_backend::NodeSide::V;
    let mut spec = PropagateSpec::new(vec![1.; 6], E::CurrentState { side: V })
        .with_channels(2)
        .with_update_expr(E::State {
            side: U,
            channel: 0,
        });
    assert!(!spec.inputs(3, false)?.neighbor_state);
    spec.active_expr = Some(E::State {
        side: U,
        channel: 1,
    });
    assert!(spec.inputs(3, false)?.neighbor_state);
    let scope = Scope::new(7, 1, &spec, 3, 2, None);
    let inputs = Inputs {
        spec: &spec,
        out_degrees: &[],
        in_degrees: &[],
        sums: &[],
    };
    assert!(inputs.encode(scope, 2, 1, &[0], &[]).is_err());
    Ok(())
}

#[test]
fn propagation_flat_pages_keep_channel_order_across_a_split_row() -> Result<()> {
    let n = crate::ops::rank::PAGE_ROWS / 3 + 2;
    let ids: Vec<_> = (0..n as u32).rev().collect();
    let state: Vec<_> = (0..n * 3).map(|i| i as f32).collect();
    let first = transfer::boundary(&state, &ids, 3, 0)?;
    let tail = transfer::boundary(&state, &ids, 3, 1)?;
    assert_eq!(first.len(), crate::ops::rank::PAGE_ROWS);
    assert_eq!(tail.len(), 5);
    let expected = state.as_chunks::<3>().0.iter().rev().flatten().copied();
    assert!(
        first
            .values()
            .iter()
            .chain(tail.values())
            .copied()
            .eq(expected)
    );
    assert!(transfer::boundary(&state, &ids, 3, 2).is_err());
    Ok(())
}

#[test]
fn propagation_selects_columns_and_preserves_global_weights_and_exact_ids() -> Result<()> {
    let mut idf = vec![1.; 301];
    idf[300] = 9.;
    let sparse = BipartiteFeatureSet::new(
        4,
        301,
        vec![0, 1, 2, 3, 5],
        vec![4, 6, 19, 19, 300],
        idf,
        None,
        None,
    )?;
    let table = NodeFeatureTable::new(4)
        .with_f32_col("unused", vec![0.; 4])?
        .with_f32_col("t", vec![12., 13., 14., 15.])?
        .with_i64_col("stamp", vec![123, 124, i64::MAX - 1, i64::MAX])?
        .with_raw_vectors(2, vec![1., 0., 1., 1., 2., 0., 0., 2.])?
        .with_sparse_feature_set(Arc::new(sparse))?;
    let masked = table.select_rows(&[3, 2])?;
    let masked = masked.prepared()?;
    assert_eq!(
        masked
            .sparse_features
            .as_ref()
            .ok_or_else(|| ipc::invalid("missing fixture value"))?
            .num_entities,
        301
    );
    assert!(table.select_rows(&[4]).is_err());
    let expr = [
        E::node_attr(U, "stamp"),
        E::node_attr(U, "t"),
        E::VecElem {
            side: U,
            dim_idx: 1,
        },
        E::SimJaccard,
        E::OutDegree { side: U },
    ]
    .into_iter()
    .reduce(|l, r| E::binary(BinaryOp::Add, l, r))
    .ok_or_else(|| ipc::invalid("missing fixture value"))?;
    let spec = PropagateSpec::new(vec![1., 2., 3., 4.], expr).with_node_features(table);
    let scope = || Scope::new(15, 2, &spec, 4, 3, None);
    let page = Inputs {
        spec: &spec,
        out_degrees: &[0, 1, 2, 3],
        in_degrees: &[],
        sums: &[],
    }
    .encode(scope(), 3, 1, &[2], &[])?;
    let ipc::Installed { program, .. } = ipc::decode(&scope(), 3, 1, &[2], page.into_bytes())?;
    assert_eq!(program.global_out_degs, [3, 2]);
    assert!(program.global_in_degs.is_empty());
    assert!(program.global_out_wsums.is_empty());
    assert_eq!(program.spec.init_state, [4., 3.]);
    let table = program
        .spec
        .node_features
        .as_ref()
        .ok_or_else(|| ipc::invalid("missing fixture value"))?;
    assert_eq!(table.f32_cols, vec![("t".into(), vec![15., 14.])]);
    assert_eq!(table.i64_cols[0].1, [i64::MAX, i64::MAX - 1]);
    assert_eq!(
        table
            .raw_vectors
            .as_ref()
            .ok_or_else(|| ipc::invalid("missing fixture value"))?
            .1,
        [0., 2., 2., 0.]
    );
    let sparse = table
        .sparse_features
        .as_ref()
        .ok_or_else(|| ipc::invalid("missing fixture value"))?;
    assert_eq!(sparse.num_entities, 2);
    assert_eq!(sparse.indices, [0, 1, 0]);
    assert_eq!(sparse.idf_weights, [1., 9.]);
    assert_eq!(sparse.node_weight_sums, [10., 1.]);
    assert!(BipartiteFeatureSet::new(2, 1, vec![0, 7, 1], vec![0], vec![1.], None, None).is_err());
    Ok(())
}

#[test]
fn propagation_storage_scales_with_distinct_mirrors() -> Result<()> {
    let n = 12288;
    let channels = 16;
    let spec = PropagateSpec::new(vec![1.; n * channels], E::CurrentState { side: U })
        .with_channels(channels);
    let degrees = vec![];
    let sums = vec![];
    let input = Inputs {
        spec: &spec,
        out_degrees: &degrees,
        in_degrees: &degrees,
        sums: &sums,
    };
    for world in [3, 12] {
        let mut sent = 0;
        let mut received = 0;
        let mut live = 0;
        let m = n / world;
        let peers: Vec<_> = (0..world)
            .map(|i| format!("127.0.0.1:{}", 7000 + i))
            .collect();
        for rank in 0..world {
            let start = rank * m;
            let ids = [((start + n - 1) % n) as u32];
            let scope = || Scope::new(23, rank, &spec, n, world, None);
            received += scope().receipt(&ids)?.len();
            let page = input.encode(scope(), start, m, &ids, &peers)?.into_bytes();
            sent += page.len();
            let ipc::Installed {
                program: job,
                bytes,
                ..
            } = ipc::decode(&scope(), start, m, &ids, page)?;
            live += bytes;
            assert_eq!(job.spec.init_state.len(), (m + 1) * channels);
        }
        let broadcast_min = n * channels * 4 * world;
        assert!(sent + received < broadcast_min / 2);
        eprintln!(
            "propagation n={n} c={channels} p={world} b={world} inputs={sent} receipts={received} resident_columns_and_vm={live} broadcast_min={broadcast_min}"
        );
    }
    Ok(())
}
