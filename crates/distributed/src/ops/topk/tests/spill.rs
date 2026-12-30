use super::*;
use tg_core::{
    Resource::{Host, Scratch},
    artifact::staging_dir,
    process_budget,
};

#[test]
fn all_methods_survive_eviction_without_upload_or_reencoding() -> Result<()> {
    const CHILD: &str = "TG_TEST_TOPK_SPILL";
    if std::env::var_os(CHILD).is_none() {
        let exact = exact_test_path!(all_methods_survive_eviction_without_upload_or_reencoding);
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", &exact, "--nocapture"])
            .env(CHILD, "1")
            .output()?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success()
                && stdout.contains("running 1 test")
                && stdout.contains("1 passed"),
            "spill child ({exact}): {stdout} {}",
            String::from_utf8_lossy(&output.stderr)
        );
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        return Ok(());
    }
    tg_runtime::ensure_builtin_backends()?;
    check_spill(Engine::Cpu)?;
    if tg_runtime::has_wgpu_backend() {
        check_spill(Engine::GpuWgpu)?;
    }
    if tg_runtime::has_cuda_backend() {
        check_spill(Engine::GpuCuda)?;
    }
    Ok(())
}

fn check_spill(engine: Engine) -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let storage = WorkerStorage::default().with_scratch_dir(&root)?;
    let budget = process_budget();
    budget.set_limit(Host, Some(1 << 20))?;
    for method in [
        Method::Jaccard,
        Method::MinHash { seed: 453 },
        Method::Cosine {
            precision: VectorPrecision::F32,
        },
        Method::Cosine {
            precision: VectorPrecision::F16,
        },
    ] {
        let p = Plan {
            method,
            workers: 1,
            nodes: 7,
            page_nodes: 4,
            tile_nodes: 2,
            ..plan()
        };
        let workers = Workers::default();
        let call = |op, body| workers.handle(&engine, op, p.job, body, &storage);
        call(
            OP_TOP_K_START,
            serde_json::to_vec(&Start {
                plan: p,
                rank: 0,
                output: None,
            })?
            .into(),
        )?;
        let mut snapshot = p.identity()?;
        for seq in 0..p.dictionary() + p.pages() {
            let data = if seq < p.dictionary() {
                Data::Dictionary(vec![1., 2.])
            } else {
                let rows = p.page(seq - p.dictionary())?;
                let n = rows.len();
                let mut ids = Vec::new();
                let mut indptr = vec![0];
                let mut sums = Vec::new();
                let mut degrees = Vec::new();
                let mut dense = Vec::new();
                let mut empty = Vec::new();
                for u in rows.clone() {
                    if u < 6 {
                        ids.push((u % 2) as u32);
                        sums.push(1. + (u % 2) as f32);
                        degrees.push(1);
                        dense.extend(if u % 2 == 0 { [1., 0.] } else { [0., 1.] });
                    } else {
                        sums.push(0.);
                        degrees.push(0);
                        dense.extend([0., 0.]);
                    }
                    empty.push(u == 6);
                    indptr.push(ids.len() as i64);
                }
                if matches!(method, Method::Cosine { .. }) {
                    Data::Vectors(VectorTileShard {
                        start_node_id: rows.start as u32,
                        num_nodes: n,
                        dim: 2,
                        normalized_data: dense,
                        is_zero_vec: empty,
                    })
                } else {
                    Data::Features(EntityTileShard {
                        start_node_id: rows.start as u32,
                        num_nodes: n,
                        num_entities: 2,
                        indptr,
                        indices: ids,
                        node_weight_sums: sums,
                        degrees,
                    })
                }
            };
            let body = page(seq, data)?;
            snapshot = advance(&snapshot, &page_id(&body));
            call(OP_TOP_K_INSTALL, body)?;
        }
        assert_eq!(workers.stats().writes, 0);
        assert_eq!(std::fs::read_dir(&root)?.count(), 0);
        let usage = budget.usage(Host)?;
        let bytes = match method {
            Method::Jaccard => 7 * 16 + 4 * 8 + 6 * 4,
            Method::MinHash { .. } => 7 * 65,
            Method::Cosine { .. } => 7 * 9,
        };
        assert_eq!(usage.resident_bytes, bytes);
        let need = usage
            .available_bytes(Some(usize::MAX))
            .ok_or_else(|| invalid("missing host limit"))?
            + bytes;
        budget.set_limit(Scratch(0), Some(0))?;
        assert!(matches!(
            budget.reserve(&[(Host, need)]),
            Err(tg_core::Error::BudgetExceeded {
                resource: Scratch(0),
                ..
            })
        ));
        assert_eq!(budget.usage(Host)?.resident_bytes, bytes);
        budget.set_limit(Scratch(0), Some(bytes))?;
        let pressure = budget.reserve(&[(Host, need)])?;
        assert_eq!(budget.usage(Host)?.resident_bytes, 0);
        assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, bytes);
        drop(pressure);
        let rows = |index| {
            let task = Task {
                version: VERSION,
                job: p.job,
                index,
                snapshot: &snapshot,
            };
            call(OP_TOP_K_RUN, serde_json::to_vec(&task)?.into())
        };
        for i in 0..p.tiles() {
            let reply = rows(i)?;
            let result = ipc::result(p, i, &snapshot, reply.clone())?;
            assert_eq!(rows(i)?, reply);
            for (row, u) in p.range(i)?.enumerate() {
                let span = result.indptr[row] as usize..result.indptr[row + 1] as usize;
                let expected = (0..6)
                    .filter(|&v| u < 6 && v != u && v % 2 == u % 2)
                    .map(|v| v as u32);
                assert!(
                    result.indices[span.clone()].iter().copied().eq(expected),
                    "{method:?}, row {u}"
                );
                assert!(result.weights[span].iter().all(|&v| v == 1.));
            }
        }
        let io = workers.stats();
        assert_eq!((io.writes, io.reads), (4, 4));
        assert_eq!(
            (io.written_bytes, io.read_bytes),
            (bytes as u64, bytes as u64)
        );
        assert!(io.hits > 0);
        eprintln!("verified spill and retry {engine:?} {method:?}: {io:?}");
        workers.release(p.job)?;
        assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
        assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
        assert_eq!(std::fs::read_dir(&root)?.count(), 0);
    }
    std::fs::remove_dir(root)?;
    Ok(())
}
