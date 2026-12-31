use super::{Engine, Result, tg};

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
        // Degrees and counts coexist with the window. Clustering starts after it drops.
        + 12 * n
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
