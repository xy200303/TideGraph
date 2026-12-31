//! A named platform implemented entirely through the public Rust facade.
use super::{Engine, Result, tg};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tg::{AnalyticsPlugin, BackendTier, GraphEntry, GraphKernel, Implementation};

static CSR_CALLS: AtomicUsize = AtomicUsize::new(0);
static CHUNK_CALLS: AtomicUsize = AtomicUsize::new(0);

fn reference_bfs(
    n: usize,
    source: u32,
    mut neighbors: impl FnMut(usize) -> Result<Vec<u32>>,
) -> Result<Vec<u32>> {
    let mut levels = vec![u32::MAX; n];
    levels[source as usize] = 0;
    let mut pending = std::collections::VecDeque::from([source]);
    while let Some(u) = pending.pop_front() {
        for v in neighbors(u as usize)? {
            if levels[v as usize] == u32::MAX {
                levels[v as usize] = levels[u as usize] + 1;
                pending.push_back(v);
            }
        }
    }
    Ok(levels)
}

struct Platform;

impl AnalyticsPlugin for Platform {
    fn name(&self) -> &str {
        "test-layout-bfs"
    }
    fn tier(&self) -> BackendTier {
        BackendTier::LocalCpu
    }
    fn check_available(&self) -> std::result::Result<(), String> {
        Ok(())
    }
    fn implementations(&self) -> &[Implementation] {
        static ENTRIES: &[Implementation] = &[
            Implementation::Graph(GraphKernel::Bfs(GraphEntry::Csr(|csr, source| {
                CSR_CALLS.fetch_add(1, Ordering::Relaxed);
                reference_bfs(csr.num_nodes, source, |u| Ok(csr.neighbors(u)?.0.to_vec()))
            }))),
            Implementation::Graph(GraphKernel::Bfs(GraphEntry::Chunks(|catalog, source| {
                CHUNK_CALLS.fetch_add(1, Ordering::Relaxed);
                reference_bfs(catalog.num_nodes, source, |u| {
                    Ok(catalog.neighbors_on_demand(u)?.0)
                })
            }))),
        ];
        ENTRIES
    }
}

#[test]
fn named_platform_prefers_exact_chunks_and_cannot_borrow_other_operators() -> Result<()> {
    let mut edges: Vec<_> = (1..257).map(|i| (0, i, 1.)).collect();
    edges.extend([(1, 257, 1.), (257, 258, 1.), (258, 1, 1.)]);
    let g = tg::import_edges(Some(260), &edges, true)?;
    let dir = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let prefix = dir.join("hub");
    g.export_ipc(&prefix)?;
    let lazy = tg::import_ipc(&prefix, 32, tg::LoadMode::Lazy)?;
    let token = tg::register_analytics_plugin(Arc::new(Platform))?;
    let named = Engine::named(token.name());
    let expected = g.bfs_on(0, Engine::Cpu)?;
    for graph in [&g, &lazy] {
        let actual = graph.bfs_on(0, named.clone())?;
        assert_eq!(&actual[..], &expected[..]);
        assert!(matches!(
            graph.bridges_on(named.clone()),
            Err(tg::Error::BackendUnsupported { .. })
        ));
    }
    assert_eq!(CSR_CALLS.load(Ordering::Relaxed), 1);
    assert_eq!(CHUNK_CALLS.load(Ordering::Relaxed), 1);
    assert!(tg::unregister_plugin(&token));
    drop(lazy);
    std::fs::remove_dir_all(dir)?;
    Ok(())
}
