//! Independent small-graph references. Run with a zero materialization
//! limit so a passing disk result cannot hide an import of the entire graph.
use super::{Engine, Result, tg};
use std::collections::{BTreeMap, BTreeSet};

type Edge = (u32, u32, f32);

fn cores(n: usize, edges: &[Edge]) -> Vec<u32> {
    let mut adj = vec![BTreeSet::new(); n];
    for &(u, v, _) in edges {
        if u != v {
            adj[u as usize].insert(v as usize);
            adj[v as usize].insert(u as usize);
        }
    }
    let mut active = vec![true; n];
    let mut out = vec![0; n];
    for k in 1..=n {
        while let Some(u) =
            (0..n).find(|&u| active[u] && adj[u].iter().filter(|&&v| active[v]).count() < k)
        {
            out[u] = k as u32 - 1;
            active[u] = false;
        }
    }
    out
}

pub(super) fn labels(n: usize, edges: &[Edge], directed: bool, rounds: u32) -> (Vec<u32>, f64) {
    let mut adj = vec![BTreeMap::<usize, f32>::new(); n];
    let mut arcs = Vec::new();
    for &(u, v, w) in edges {
        let (a, b) = (u as usize, v as usize);
        arcs.push((a, b, f64::from(w)));
        if !directed && u != v {
            arcs.push((b, a, f64::from(w)));
        }
        for (x, y) in [(a, b), (b, a)] {
            let vote = adj[x].entry(y).or_default();
            if directed {
                *vote = vote.max(w);
            } else {
                *vote += w;
            }
            if a == b {
                break;
            }
        }
    }
    let mut cur: Vec<_> = (0..n).collect();
    for r in 0..rounds {
        cur = adj
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let mut votes = BTreeMap::<usize, f32>::new();
                for (&v, &w) in row {
                    *votes.entry(cur[v]).or_default() += w;
                }
                let best = votes
                    .into_iter()
                    .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
                    .map_or(cur[i], |v| v.0);
                if (i + r as usize).is_multiple_of(2) {
                    best
                } else {
                    best.min(cur[i])
                }
            })
            .collect();
    }
    let mut groups = Vec::new();
    let ids = cur
        .iter()
        .map(|&x| {
            groups.iter().position(|&y| x == y).unwrap_or_else(|| {
                groups.push(x);
                groups.len() - 1
            }) as u32
        })
        .collect();
    let total: f64 = arcs.iter().map(|v| v.2).sum();
    let q = groups
        .into_iter()
        .map(|g| {
            let mut inside = 0.;
            let mut incident = 0.;
            for &(u, v, w) in &arcs {
                if cur[u] == g {
                    incident += w;
                }
                if cur[v] == g {
                    incident += w;
                }
                if cur[u] == g && cur[v] == g {
                    inside += w;
                }
            }
            inside / total - (incident / (2. * total)).powi(2)
        })
        .sum();
    (ids, q)
}

// Enumerate triples in vertex-ID order, independently of the DAG and its joins.
pub(super) fn triangles(n: usize, edges: &[Edge]) -> (Vec<u64>, Vec<f32>) {
    let mut adj = vec![BTreeSet::new(); n];
    for &(u, v, _) in edges {
        let (a, b) = (u as usize, v as usize);
        if a != b {
            adj[a].insert(b);
            adj[b].insert(a);
        }
    }
    let mut counts = vec![0; n];
    for a in 0..n {
        for b in a + 1..n {
            if !adj[a].contains(&b) {
                continue;
            }
            for c in b + 1..n {
                if adj[b].contains(&c) && adj[a].contains(&c) {
                    for v in [a, b, c] {
                        counts[v] += 1;
                    }
                }
            }
        }
    }
    let coefficients = adj
        .iter()
        .zip(&counts)
        .map(|(row, &t)| {
            let d = row.len();
            if d < 2 {
                0.
            } else {
                (2 * t) as f32 / (d * (d - 1)) as f32
            }
        })
        .collect();
    (counts, coefficients)
}

pub(super) fn check(dir: &std::path::Path, mesh: &Engine) -> Result<()> {
    let n = 73;
    let mut edges = vec![(0, 0, 4.), (7, 7, 9.), (2, 3, 8.), (2, 3, 7.), (3, 2, 9.)];
    for u in 1..72 {
        edges.push((u, 0, 2.));
        edges.push((0, u, 1.));
        if u > 1 {
            edges.push((u, (u - 1) / 2, 3.));
        }
        if u % 4 == 0 {
            edges.push((u / 4, u, 5.));
        }
    }
    let expected = cores(n, &edges);
    let (counts, coefficients) = triangles(n, &edges);
    for directed in [false, true] {
        let graph = tg::import_edges(Some(n), &edges, directed)?;
        let root = dir.join(if directed {
            "neighbors-directed"
        } else {
            "neighbors-undirected"
        });
        graph.export_graphar(&root, 13)?;
        let ipc = root.join("snapshot");
        graph.export_ipc(&ipc)?;
        let disk = [
            tg::import_graphar(&root, tg::LoadMode::Lazy)?,
            tg::import_ipc(&ipc, 11, tg::LoadMode::Lazy)?,
        ];
        if tg::has_wgpu_backend() {
            for g in &disk {
                let start = tg::ExecutionWork::current();
                assert_eq!(g.k_core_on(Engine::GpuWgpu)?, expected);
                let tri = g.triangles_on(Engine::GpuWgpu)?;
                assert_eq!(tri.per_node_triangles, counts);
                assert_eq!(tri.local_clustering, coefficients);
                for rounds in [1, 6] {
                    let (want, q) = labels(n, &edges, directed, rounds);
                    let got = g.lpa_on(rounds, Engine::GpuWgpu)?;
                    assert_eq!(got.labels, want);
                    assert!((got.modularity - q).abs() < 1e-6);
                }
                let work = start.since();
                assert_eq!(
                    (
                        work.full_materializations,
                        work.full_transposes,
                        work.full_csc_builds,
                        work.cpu_kernel_calls
                    ),
                    (0, 0, 0, 0)
                );
                assert!(work.gpu_upload_bytes > 0);
                assert!(!g.has_gpu_cache());
            }
        }
        for (g, engine) in [
            (&graph, Engine::Cpu),
            (&graph, mesh.clone()),
            (&disk[0], Engine::Cpu),
            (&disk[1], Engine::Cpu),
            (&disk[1], mesh.clone()),
        ]
        .into_iter()
        .chain(tg::has_wgpu_backend().then_some((&graph, Engine::GpuWgpu)))
        {
            assert_eq!(
                g.k_core_on(engine.clone())?,
                expected,
                "{engine:?} directed={directed}"
            );
            let tri = g.triangles_on(engine.clone())?;
            assert_eq!(
                tri.per_node_triangles, counts,
                "{engine:?} directed={directed}"
            );
            assert_eq!(tri.local_clustering, coefficients);
            assert_eq!(tri.total_triangles, counts.iter().sum::<u64>() / 3);
            for rounds in [1, 6] {
                let (want, q) = labels(n, &edges, directed, rounds);
                let got = g.lpa_on(rounds, engine.clone())?;
                assert_eq!(
                    got.labels, want,
                    "{engine:?} directed={directed} round={rounds}"
                );
                assert!(
                    (q - got.modularity).abs() < 1e-6,
                    "{engine:?} directed={directed}: {q} vs {}",
                    got.modularity
                );
            }
        }
    }
    Ok(())
}

#[test]
fn triangle_source_window_splits_and_outputs_outlive_mount() -> Result<()> {
    use tg_core::{CatalogSource, Resource::Host, ResourceBudget};
    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("clique");
    let n = 6;
    let edges: Vec<_> = (0..n as u32)
        .flat_map(|u| (u + 1..n as u32).map(move |v| (u, v, 1.)))
        .collect();
    tg::import_edges(Some(n), &edges, false)?.export_ipc(&prefix)?;
    let source = CatalogSource::Ipc {
        prefix: &prefix,
        chunk_nodes: n,
    };
    let index = source.mount_bytes(source.index_bytes()?)?;
    let catalog = source.open()?;
    // Keep a single source row of five forward IDs and five candidate pairs.
    // The single physical chunk must be split across several join windows.
    let needed = index
        + catalog.single_window_bytes()?
        + 16 * n
        + 4 * 5
        + (n + 1) * size_of::<usize>()
        + 12 * 5;
    let budget = ResourceBudget::new("triangle-split", [(Host, ((needed - 1) * 5).div_ceil(4))]);
    let mounted = tg::Graph::from_catalog(catalog.retain_mount(
        budget.reserve(&[(Host, index)])?,
        index,
        budget.clone(),
    )?);
    assert!(matches!(
        mounted.triangles_on(Engine::Cpu),
        Err(tg::Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, index);
    budget.set_limit(Host, Some((needed * 5).div_ceil(4)))?;
    let tri = mounted.triangles_on(Engine::Cpu)?;
    assert_eq!(tri.total_triangles, 20);
    assert_eq!(tri.per_node_triangles, vec![10; n]);
    assert_eq!(tri.local_clustering, vec![1.; n]);
    assert_eq!(budget.usage(Host)?.peak_bytes, needed);
    drop(mounted);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 12 * n);
    let arrow = tri.per_node_triangles.into_arrow();
    drop(tri.local_clustering);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 8 * n);
    drop(arrow);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    std::fs::remove_dir_all(root)?;
    Ok(())
}
