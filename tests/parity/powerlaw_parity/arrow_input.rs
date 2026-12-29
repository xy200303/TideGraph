//! Hub traversal has an independent one-hop reference regardless of loader.
use super::{Engine, Error, WorkerServer, tg};
use arrow_array::{ArrayRef, RecordBatch, UInt32Array};
use std::sync::Arc;

#[test]
fn arrow_pages_with_hubs_and_parallel_edges() -> tg::Result<()> {
    let n = 4097u32;
    let mut src = Vec::with_capacity(2 * n as usize);
    let mut dst = Vec::with_capacity(2 * n as usize);
    for i in 1..n {
        src.push(0);
        dst.push(i);
        src.push(i & (i - 1));
        dst.push(i);
    }
    let input = RecordBatch::try_from_iter([
        ("src", Arc::new(UInt32Array::from(src)) as ArrayRef),
        ("dst", Arc::new(UInt32Array::from(dst)) as ArrayRef),
    ])?;
    let pages = [
        input.slice(0, 2071),
        input.slice(2071, input.num_rows() - 2071),
    ];
    let opts = tg::ArrowEdgeOpts {
        chunk_nodes: 512,
        directed: false,
        ..Default::default()
    };
    let source = tg::GraphSource::Arrow {
        batches: &pages,
        opts: &opts,
    };
    let planner = tg::ExecutionPlanner::default();
    let full = planner.import(source, tg::LoadMode::Full, &Default::default())?;
    let lazy = planner.import(source, tg::LoadMode::Lazy, &Default::default())?;
    let forward = |mode| -> tg::Result<tg::Graph> {
        let stream = planner.arrow_stream(opts.clone(), mode, Default::default(), usize::MAX);
        Ok(pages
            .iter()
            .cloned()
            .try_fold(stream, tg::ArrowStream::push)?
            .finish()?
            .into_graph())
    };
    let resident = forward(tg::LoadMode::Full)?;
    let bucketed = forward(tg::LoadMode::Lazy)?;
    let graphs = [&full, &lazy, &resident, &bucketed];
    let mut hops = vec![1; n as usize];
    hops[0] = 0;
    let check = |engine: Engine| -> tg::Result<()> {
        for graph in graphs {
            assert_eq!(graph.logical_num_edges(), 8192);
            assert_eq!(graph.num_edges(), 16384);
            assert_eq!(graph.bfs_on(0, engine.clone())?, hops);
            assert_eq!(graph.wcc_on(engine.clone())?, vec![0; n as usize]);
        }
        Ok(())
    };
    check(Engine::Cpu)?;
    if tg::has_gpu_backend() {
        check(Engine::Gpu)?;
    } else {
        for graph in graphs {
            assert!(matches!(
                graph.bfs_on(0, Engine::Gpu),
                Err(Error::BackendNotAvailable { .. } | Error::BackendUnsupported { .. })
            ));
        }
    }
    if tg::has_flight_transport() {
        let mut workers = (0..3)
            .map(|_| WorkerServer::spawn("127.0.0.1:0", Engine::Cpu))
            .collect::<tg::Result<Vec<_>>>()?;
        let peers: Vec<_> = workers.iter().map(|w| w.local_addr().to_string()).collect();
        let cluster = tg::connect_cluster(peers, Some("arrow_import_parity"))?;
        let result = check(cluster.engine());
        for worker in &mut workers {
            worker.shutdown()
        }
        result?;
    }
    Ok(())
}
