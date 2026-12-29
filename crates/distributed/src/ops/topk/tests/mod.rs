macro_rules! exact_test_path {
    ($test_fn:ident) => {{
        let _: fn() -> Result<()> = $test_fn;
        let module = module_path!();
        let rel = match module.split_once("::") {
            Some((_, rest)) => rest,
            None => module,
        };
        format!("{rel}::{}", stringify!($test_fn))
    }};
}

pub(super) mod restart;
mod spill;
use super::{ipc::Data, *};
use crate::protocol::WorkerStorage;
use crate::protocol::{OP_TOP_K_INSTALL, OP_TOP_K_RUN, OP_TOP_K_START};
use bytes::Bytes;
use tg_backend::Engine;
use tg_core::{CsrGraph, EntityTileShard, VectorTileShard};

fn plan() -> Plan {
    Plan {
        version: VERSION,
        job: 72,
        nodes: 4,
        width: 2,
        tile_nodes: 1,
        page_nodes: 1,
        workers: 2,
        method: Method::Cosine {
            precision: VectorPrecision::F32,
        },
        top_k: 2,
        threshold_tau: 0.1,
    }
}

fn vector() -> VectorTileShard {
    VectorTileShard {
        start_node_id: 0,
        num_nodes: 1,
        dim: 2,
        normalized_data: vec![1., 0.],
        is_zero_vec: vec![false],
    }
}

fn page(index: usize, data: Data) -> Result<Bytes> {
    Ok(ipc::encode(plan().job, index, data)?.into_bytes())
}

#[test]
fn ipc_rejects_bad_lists_and_wrong_page_identity() -> Result<()> {
    let p = plan();
    let valid = page(0, Data::Vectors(vector()))?;
    ipc::input(p, 0, valid.clone())?;
    for end in 0..valid.len() {
        assert!(ipc::input(p, 0, valid.slice(..end)).is_err());
    }
    let mut damaged = valid.to_vec();
    damaged[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(ipc::input(p, 0, damaged.into()).is_err());
    assert!(ipc::input(Plan { job: 99, ..p }, 0, valid.clone()).is_err());
    assert!(ipc::input(p, 1, valid.clone()).is_err());
    assert!(ipc::input(Plan { width: 3, ..p }, 0, valid).is_err());
    let mut v = vector();
    v.is_zero_vec.clear();
    assert!(ipc::input(p, 0, page(0, Data::Vectors(v))?).is_err());
    let mut v = vector();
    v.is_zero_vec[0] = true;
    assert!(ipc::input(p, 0, page(0, Data::Vectors(v))?).is_err());
    let mut v = vector();
    v.normalized_data[0] = f32::NAN;
    assert!(ipc::input(p, 0, page(0, Data::Vectors(v))?).is_err());
    let p = Plan {
        method: Method::Jaccard,
        ..p
    };
    let tile = EntityTileShard {
        start_node_id: 0,
        num_nodes: 1,
        num_entities: 2,
        indptr: vec![0, 2],
        indices: vec![0, 1],
        degrees: vec![2],
        node_weight_sums: vec![2.],
    };
    let decode = |t| ipc::input(p, 1, page(1, Data::Features(t))?);
    let valid = page(1, Data::Features(tile.clone()))?;
    for end in 0..valid.len() {
        assert!(ipc::input(p, 1, valid.slice(..end)).is_err());
    }
    decode(tile.clone())?;
    for ids in [vec![0, 2], vec![1, 1], vec![1, 0]] {
        assert!(
            decode(EntityTileShard {
                indices: ids,
                ..tile.clone()
            })
            .is_err()
        );
    }
    assert!(
        decode(EntityTileShard {
            degrees: vec![1],
            ..tile.clone()
        })
        .is_err()
    );
    assert!(
        decode(EntityTileShard {
            indptr: vec![0, -1],
            ..tile
        })
        .is_err()
    );
    Ok(())
}

#[test]
fn tasks_need_complete_snapshot_and_retries_do_not_append_twice() -> Result<()> {
    tg_runtime::ensure_builtin_backends()?;
    let workers = Workers::default();
    let p = plan();
    let call = |op, body| workers.handle(&Engine::Cpu, op, p.job, body, &WorkerStorage::default());
    let start = |rank| {
        call(
            OP_TOP_K_START,
            serde_json::to_vec(&Start {
                plan: p,
                rank,
                output: None,
            })?
            .into(),
        )
    };
    let run = |index, snapshot: &str| {
        call(
            OP_TOP_K_RUN,
            serde_json::to_vec(&Task {
                version: VERSION,
                job: p.job,
                index,
                snapshot,
            })?
            .into(),
        )
    };
    let mut key = p.identity()?;
    assert!(run(0, &key).is_err());
    assert_eq!(start(0)?, start(0)?);
    assert!(start(1).is_err());
    assert_eq!(workers.count()?, 1);
    assert!(call(OP_TOP_K_INSTALL, page(1, Data::Vectors(vector()))?).is_err());
    for index in 0..p.tiles() {
        assert!(run(0, &key).is_err());
        let input = page(index, Data::Vectors(vector()))?;
        key = advance(&key, &page_id(&input));
        let ack = call(OP_TOP_K_INSTALL, input.clone())?;
        assert_eq!(ack.as_ref(), key.as_bytes());
        assert_eq!(call(OP_TOP_K_INSTALL, input)?, ack);
        let mut changed = vector();
        changed.normalized_data.reverse();
        assert!(call(OP_TOP_K_INSTALL, page(index, Data::Vectors(changed))?).is_err());
        assert!(start(0).is_err());
    }
    assert!(run(1, &key).is_err());
    assert!(run(2, &key).is_err());
    assert!(run(0, "wrong").is_err());
    let first = run(0, &key)?;
    assert_eq!(run(0, &key)?, first);
    assert!(ipc::result(p, 0, "wrong", first.clone()).is_err());
    assert!(ipc::result(p, 2, &key, first.clone()).is_err());
    assert_eq!(ipc::result(p, 0, &key, first)?.indices, [1, 2]);
    let second = run(2, &key)?;
    assert_eq!(ipc::result(p, 2, &key, second)?.indices, [0, 1]);
    assert!(run(0, &key).is_err());
    workers.release(p.job)?;
    workers.release(p.job)?;
    assert!(run(2, &key).is_err());
    assert_eq!(workers.count()?, 0);
    Ok(())
}

#[test]
fn reject_rows_outside_top_k_contract() -> Result<()> {
    let p = plan();
    for ids in [vec![0], vec![4], vec![1, 2, 3], vec![1, 1], vec![2, 1]] {
        let csr = CsrGraph::new_tile(
            1,
            vec![0, ids.len() as i64],
            ids.clone(),
            vec![1.; ids.len()],
        )?;
        let page = page(0, Data::rows(csr, "digest".into()))?;
        assert!(ipc::result(p, 0, "digest", page).is_err());
    }
    Ok(())
}

#[test]
fn shared_output_rejects_replay_across_jobs_and_reuses_lost_reply() -> Result<()> {
    use crate::protocol::OP_TOP_K_WRITE;
    use tg_core::{Resource, StreamingGraphArWriter, process_budget};
    // This test changes a process-wide limit. Keep other in-flight jobs isolated.
    const CHILD: &str = "TG_TEST_TOPK_RECEIPT_QUOTA";
    if std::env::var_os(CHILD).is_none() {
        let exact =
            exact_test_path!(shared_output_rejects_replay_across_jobs_and_reuses_lost_reply);
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", &exact, "--nocapture"])
            .env(CHILD, "1")
            .output()?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success()
                && stdout.contains("running 1 test")
                && stdout.contains("1 passed"),
            "receipt child ({exact}) output: {stdout} {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return Ok(());
    }
    tg_runtime::ensure_builtin_backends()?;
    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let workers = Workers::default();
    let p = Plan {
        workers: 1,
        ..plan()
    };
    let mut writer = StreamingGraphArWriter::new(&root.join("out"), p.nodes, p.tile_nodes)?;
    let output = writer.share(
        &root,
        p.identity()?,
        false,
        &tg_core::CancellationToken::default(),
    )?;
    let mut bad = serde_json::to_value(&output)?;
    bad["stage"] = serde_json::json!(".stage-1-2/../other");
    let bad: tg_core::SharedOutput = serde_json::from_value(bad)?;
    assert!(
        bad.verify(&root, &p.identity()?, p.nodes, p.tile_nodes)
            .is_err()
    );
    assert!(
        output
            .verify(&root, "other", p.nodes, p.tile_nodes)
            .is_err()
    );
    let start = Bytes::from(serde_json::to_vec(&Start {
        plan: p,
        rank: 0,
        output: Some(output.clone()),
    })?);
    assert!(
        workers
            .handle(
                &Engine::Cpu,
                OP_TOP_K_START,
                p.job,
                start.clone(),
                &WorkerStorage::default()
            )
            .is_err()
    );
    let storage = WorkerStorage::default().with_output_root(&root)?;
    let call = |op, body| workers.handle(&Engine::Cpu, op, p.job, body, &storage);
    call(OP_TOP_K_START, start.clone())?;
    let mut snapshot = p.identity()?;
    for index in 0..p.pages() {
        let bytes = page(index, Data::Vectors(vector()))?;
        snapshot = advance(&snapshot, &page_id(&bytes));
        call(OP_TOP_K_INSTALL, bytes)?;
    }
    let submit = |op, index, snapshot: &str| {
        call(
            op,
            serde_json::to_vec(&Task {
                version: VERSION,
                job: p.job,
                index,
                snapshot,
            })?
            .into(),
        )
    };
    assert!(submit(OP_TOP_K_RUN, 0, &snapshot).is_err());
    assert!(submit(OP_TOP_K_WRITE, 1, &snapshot).is_err());
    assert!(submit(OP_TOP_K_WRITE, 0, "other").is_err());
    let budget = process_budget();
    let limit = budget.usage(Resource::Flight)?.limit_bytes;
    budget.set_limit(Resource::Flight, Some(0))?;
    assert!(matches!(
        submit(OP_TOP_K_WRITE, 0, &snapshot),
        Err(tg_core::Error::BudgetExceeded {
            resource: Resource::Flight,
            ..
        })
    ));
    let held = budget.usage(Resource::Host)?;
    assert_eq!((held.resident_bytes, held.reserved_bytes), (0, 4096));
    budget.set_limit(Resource::Flight, limit)?;
    let reply = submit(OP_TOP_K_WRITE, 0, &snapshot)?;
    assert_eq!(submit(OP_TOP_K_WRITE, 0, &snapshot)?, reply);
    let decode = || -> Result<_> { Ok(serde_json::from_slice::<Completion>(&reply)?.partition) };
    assert!(writer.bind_shared(decode()?, 0..2, p.top_k).is_err());
    assert!(writer.bind_shared(decode()?, 0..p.tiles(), 1).is_err());
    let receipt = writer.bind_shared(decode()?, 0..p.tiles(), p.top_k)?;
    writer.accept_partition(receipt)?;
    let again = writer.bind_shared(decode()?, 0..p.tiles(), p.top_k)?;
    assert!(writer.accept_partition(again).is_err());
    assert_eq!(budget.usage(Resource::Flight)?.reserved_bytes, reply.len());
    let stale = decode()?;
    drop(reply);
    assert_eq!(budget.usage(Resource::Flight)?.reserved_bytes, 0);
    workers.release(p.job)?;
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    drop(writer);
    assert!(call(OP_TOP_K_START, start).is_err());
    let mut other = StreamingGraphArWriter::new(&root.join("out"), p.nodes, p.tile_nodes)?;
    other.share(
        &root,
        p.identity()?,
        false,
        &tg_core::CancellationToken::default(),
    )?;
    assert!(other.bind_shared(stale, 0..p.tiles(), p.top_k).is_err());
    drop(other);
    assert_eq!(workers.count()?, 0);
    std::fs::remove_dir(root)?;
    Ok(())
}

#[test]
fn paged_idf_must_match_exact_feature_sums_before_installation() -> Result<()> {
    tg_runtime::ensure_builtin_backends()?;
    let p = Plan {
        width: PAGE_ROWS + 1,
        method: Method::Jaccard,
        ..plan()
    };
    let workers = Workers::default();
    let call = |op, body| workers.handle(&Engine::Cpu, op, p.job, body, &WorkerStorage::default());
    call(
        OP_TOP_K_START,
        serde_json::to_vec(&Start {
            plan: p,
            rank: 0,
            output: None,
        })?
        .into(),
    )?;
    call(
        OP_TOP_K_INSTALL,
        page(0, Data::Dictionary(vec![1.; PAGE_ROWS]))?,
    )?;
    assert!(call(OP_TOP_K_INSTALL, page(1, Data::Dictionary(vec![2., 1.]))?).is_err());
    call(OP_TOP_K_INSTALL, page(1, Data::Dictionary(vec![2.]))?)?;
    let tile = |weight| {
        Data::Features(EntityTileShard {
            start_node_id: 0,
            num_nodes: 1,
            num_entities: p.width,
            indptr: vec![0, 2],
            indices: vec![0, PAGE_ROWS as u32],
            degrees: vec![2],
            node_weight_sums: vec![weight],
        })
    };
    assert!(call(OP_TOP_K_INSTALL, page(2, tile(2.))?).is_err());
    call(OP_TOP_K_INSTALL, page(2, tile(3.))?)?;
    workers.release(p.job)
}
