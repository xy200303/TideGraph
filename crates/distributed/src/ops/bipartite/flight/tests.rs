use super::*;

fn installation(scope: Scope, seed: f32) -> Result<Bytes> {
    let tile = EntityTileShard {
        start_node_id: scope.start,
        num_nodes: 2,
        num_entities: 1,
        indptr: vec![0, 1, 1],
        indices: vec![0],
        degrees: vec![1, 0],
        node_weight_sums: vec![2., 0.],
    };
    Ok(scope
        .encode(Input {
            tile,
            idf: vec![2.],
            seed: vec![seed, 1. - seed],
        })?
        .into_bytes())
}

#[test]
fn implicit_ppr_replay_preserves_one_transition_and_rejects_foreign_columns() -> Result<()> {
    let scope = Scope {
        job: 88,
        rank: 1,
        start: 2,
        nodes: 2,
        features: 1,
        alpha_bits: 0.5f32.to_bits(),
        rounds: 2,
    };
    let jobs = Jobs::default();
    let call = |op, data| jobs.handle(&Engine::Cpu, op, scope.job, data);
    let first = installation(scope, 0.5)?;
    assert!(
        jobs.handle(&Engine::Cpu, OP_BIP_INSTALL, 89, first.clone())
            .is_err()
    );
    assert!(call(OP_BIP_INSTALL, first.slice(..first.len() - 1)).is_err());
    let receipt = call(OP_BIP_INSTALL, first.clone())?;
    assert!(call(OP_BIP_INSTALL, installation(scope, 0.25)?).is_err());
    let scatter = scope.step(1, Phase::Scatter);
    let gather = scope.step(1, Phase::Gather);
    let export = scope.step(1, Phase::Export);
    let advance = gather.encode(0.75, vec![0.5])?.into_bytes();
    assert!(call(OP_BIP_ADVANCE, advance.clone()).is_err());
    assert!(call(OP_BIP_READ, scope.step(2, Phase::Scatter).control()?).is_err());
    let data = call(OP_BIP_READ, scatter.control()?)?;
    let (dangling, z) = scatter.decode(data.clone())?;
    assert_eq!(dangling, 0.5);
    assert_eq!(z.values().as_ref(), &[0.5]);
    assert_eq!(call(OP_BIP_READ, scatter.control()?)?, data);
    assert!(call(OP_BIP_READ, export.control()?).is_err());
    assert!(call(OP_BIP_ADVANCE, advance.slice(..advance.len() - 1)).is_err());
    let foreign = Scope { rank: 0, ..scope }.step(1, Phase::Gather);
    assert!(
        call(
            OP_BIP_ADVANCE,
            foreign.encode(0.75, vec![0.5])?.into_bytes()
        )
        .is_err()
    );
    assert!(call(OP_BIP_ADVANCE, gather.encode(0.75, vec![])?.into_bytes()).is_err());
    let answer = call(OP_BIP_ADVANCE, advance.clone())?;
    assert_eq!(gather.residual(&answer)?, 0.25);
    assert_eq!(call(OP_BIP_INSTALL, first)?, receipt);
    assert_eq!(call(OP_BIP_ADVANCE, advance)?, answer);
    assert!(
        call(
            OP_BIP_ADVANCE,
            gather.encode(0.75, vec![0.25])?.into_bytes()
        )
        .is_err()
    );
    let (_, x) = export.decode(call(OP_BIP_READ, export.control()?)?)?;
    assert_eq!(x.values().as_ref(), &[0.625, 0.375]);
    assert!(call(OP_BIP_READ, scatter.control()?).is_err());
    let second = scope.step(2, Phase::Scatter);
    let (mass, z) = second.decode(call(OP_BIP_READ, second.control()?)?)?;
    assert_eq!(mass, 0.375);
    assert_eq!(z.values().as_ref(), &[0.625]);
    jobs.release(scope.job)?;
    assert!(call(OP_BIP_READ, second.control()?).is_err());
    Ok(())
}
