use super::*;
use crate::artifact::staging_dir;
use std::fs;

fn open(
    root: &Path,
    nodes: usize,
    limit_bytes: usize,
) -> Result<(VertexPages, Arc<ResourceBudget>)> {
    let budget = ResourceBudget::new(
        "pages",
        [(Resource::Host, 1 << 20), (Resource::Scratch(0), 1 << 20)],
    );
    let layout = PageLayout::fit(nodes, limit_bytes)?;
    let mut quota = budget.reserve(&[
        (Resource::Host, layout.minimum_bytes()),
        (Resource::Scratch(0), layout.scratch_bytes()),
    ])?;
    let pages = VertexPages::new(layout, u32::MAX, root, &mut quota)?;
    Ok((pages, budget))
}

#[test]
fn one_frame_roundtrips_dirty_pages_and_skips_untouched_ranges() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    fs::write(root.join("sentinel"), b"keep")?;
    let n = 7 * PAGE_NODES + 31;
    let (mut pages, budget) = open(&root, n, 13000)?;
    assert_eq!(pages.frames.len(), 1);
    let mut expected = vec![u32::MAX; n];
    for i in [0, 1027, 2048, 1028, 0, 7 * PAGE_NODES + 30] {
        let was_new = expected[i] == u32::MAX;
        assert_eq!(pages.set_if_initial(i as u32, i as u32)?, was_new);
        expected[i] = i as u32;
    }
    assert!(pages.set_if_initial(n as u32, 9).is_err());
    let mut cursor = 0;
    pages.visit(&mut |start, batch| {
        assert_eq!(start, cursor);
        assert_eq!(batch, &expected[start..start + batch.len()]);
        cursor += batch.len();
        Ok(())
    })?;
    assert_eq!(cursor, n);
    assert_eq!(pages.stats().writes, 5);
    assert_eq!(pages.stats().written_bytes, 5 * PAGE_BYTES as u64);
    let writes = pages.stats().writes;
    pages.visit(&mut |_, _| Ok(()))?;
    assert_eq!(pages.stats().writes, writes);
    drop(pages);
    for r in [Resource::Host, Resource::Scratch(0)] {
        assert_eq!(budget.usage(r)?.reserved_bytes, 0);
    }
    assert_eq!(fs::read_dir(&root)?.count(), 1);
    assert_eq!(fs::read(root.join("sentinel"))?, b"keep");
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn hits_skip_pressure_sampling_until_a_fault_or_delivery() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let (mut pages, budget) = open(&root, 6 * PAGE_NODES, 1 << 18)?;
    pages.page_mut(0)?[0] = 42;
    pages.page_mut(1)?[0] = 43;
    // Make the next pressure check due without relying on a sleep.
    let due = Instant::now() - Duration::from_secs(1);
    pages.last_sample = due;
    for _ in 0..4096 {
        assert_eq!(pages.page(0)?[0], 42);
        assert!(!pages.set_if_initial(0, 99)?);
    }
    assert_eq!(pages.last_sample, due);
    assert_eq!(pages.stats().pressure_releases, 0);
    assert_eq!(pages.page(2)?[0], u32::MAX);
    assert_ne!(pages.last_sample, due);
    pages.last_sample = due;
    assert_eq!(pages.output_page(3)?[0], u32::MAX);
    assert_ne!(pages.last_sample, due);
    assert_eq!(pages.page(1)?[0], 43);
    assert_eq!(pages.page(0)?[0], 42);
    drop(pages);
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    fs::remove_dir(root)?;
    Ok(())
}

#[test]
fn live_pressure_releases_frames_then_readmits_only_after_misses() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let (mut pages, budget) = open(&root, 10 * PAGE_NODES, 1 << 18)?;
    for i in 0..10 {
        pages.set_if_initial((i * PAGE_NODES) as u32, i as u32)?;
    }
    let before = budget.usage(Resource::Host)?.reserved_bytes;
    assert_eq!(pages.frames.len(), 10);
    pages.adjust(Some(0))?;
    assert_eq!(pages.frames.len(), 1);
    assert_eq!(pages.stats().pressure_releases, 9);
    assert_eq!(
        budget.usage(Resource::Host)?.reserved_bytes + 9 * PAGE_BYTES,
        before
    );
    for p in (0..10).rev() {
        assert_eq!(pages.page(p)?[0], p as u32);
    }
    pages.adjust(Some(1 << 20))?;
    assert_eq!(pages.frames.len(), 2);
    let mut other = open(&root, 10 * PAGE_NODES, 13000)?.0;
    assert!(other.set_if_initial(0, 99)?);
    other.set_if_initial(4096, 1)?;
    assert_eq!(pages.page(0)?[0], 0);
    drop(pages);
    assert_eq!(other.page(0)?[0], 99);
    drop(other);
    assert_eq!(fs::read_dir(&root)?.count(), 0);
    fs::remove_dir(root)?;
    Ok(())
}

#[test]
fn failed_eviction_keeps_dirty_state_and_existing_file() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let blocker = root.join("foreign");
    fs::write(&blocker, b"owned by user")?;
    let (mut pages, budget) = open(&blocker, 2048, 13000)?;
    assert!(pages.set_if_initial(2, 8)?);
    assert!(pages.set_if_initial(1024, 2).is_err());
    assert_eq!(pages.page(0)?[2], 8);
    assert_eq!(pages.stats().writes, 0);
    drop(pages);
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    assert_eq!(budget.usage(Resource::Scratch(0))?.reserved_bytes, 0);
    assert_eq!(fs::read(&blocker)?, b"owned by user");
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn reset_discards_both_spilled_and_live_accumulators() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let budget = ResourceBudget::new(
        "rank",
        [(Resource::Host, 1 << 20), (Resource::Scratch(0), 1 << 20)],
    );
    let layout = PageLayout::<f64>::fit(2 * PAGE_NODES + 1, 0)?;
    let mut quota = budget.reserve(&[
        (Resource::Host, layout.minimum_bytes()),
        (Resource::Scratch(0), layout.scratch_bytes()),
    ])?;
    let mut pages = VertexPages::new(layout, 0.0, &root, &mut quota)?;
    pages.page_mut(0)?[7] = 0.125;
    pages.page_mut(2)?[0] = 0.25;
    assert_eq!(pages.output_page(0)?[7], 0.125);
    pages.page_mut(0)?[7] = 0.5;
    let before = pages.stats();
    assert_eq!((before.writes, before.reads), (2, 1));
    pages.reset();
    assert_eq!(pages.output_page(2)?, &[0.0]);
    assert_eq!(pages.output_page(0)?[7], 0.0);
    assert_eq!(pages.stats().writes, before.writes);
    assert_eq!(pages.stats().reads, before.reads);
    pages.page_mut(2)?[0] += 0.75;
    pages.page_mut(0)?[7] += 0.125;
    assert_eq!(pages.output_page(2)?, &[0.75]);
    assert_eq!(pages.output_page(0)?[7], 0.125);
    assert_eq!(pages.stats().written_bytes, 4 * 8192);
    drop(pages);
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    assert_eq!(budget.usage(Resource::Scratch(0))?.reserved_bytes, 0);
    fs::remove_dir(root)?;
    Ok(())
}

// Choose a measured host reading that crosses the 80% watermark by exactly
// the given number of bytes. Resident frames are already in the OS reading.
fn free_for_deficit(budget: &ResourceBudget, deficit_bytes: usize) -> Result<usize> {
    let usage = budget.usage(Resource::Host)?;
    let raw = ((usage.reserved_bytes - deficit_bytes) * 5).div_ceil(4);
    let free = raw - usage.resident_bytes;
    assert_eq!(usage.shortfall_bytes(Some(free), 0), deficit_bytes);
    Ok(free)
}

#[test]
fn pressure_releases_only_missing_pages_and_prefers_clean_frames() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let (mut pages, budget) = open(&root, 10 * PAGE_NODES, 1 << 18)?;
    // Make slot 0 the only clean frame. Its replacement needs the base lease.
    assert_eq!(pages.page(0)?[0], u32::MAX);
    for p in 1..10 {
        pages.page_mut(p)?[0] = p as u32;
    }
    let before = budget.usage(Resource::Host)?;
    pages.adjust(Some(free_for_deficit(&budget, 0)?))?;
    assert_eq!(pages.stats().pressure_releases, 0);
    pages.adjust(Some(free_for_deficit(&budget, 1)?))?;
    assert_eq!(pages.frames.len(), 9);
    assert!(pages.frames[0]._lease.is_none());
    assert_eq!(pages.stats().writes, 0);
    assert_eq!(pages.page(9)?[0], 9);
    assert_eq!(
        budget.usage(Resource::Host)?.reserved_bytes + PAGE_BYTES,
        before.reserved_bytes
    );
    pages.adjust(Some(1 << 20))?;
    assert_eq!(pages.frames.len(), 9);
    pages.adjust(Some(free_for_deficit(&budget, PAGE_BYTES + 1)?))?;
    assert_eq!(pages.frames.len(), 7);
    assert_eq!(pages.stats().pressure_releases, 3);
    assert_eq!(pages.stats().writes, 2);
    assert_eq!(pages.stats().written_bytes, 2 * PAGE_BYTES as u64);
    assert_eq!(
        budget.usage(Resource::Host)?.resident_bytes + 3 * PAGE_BYTES,
        before.resident_bytes
    );
    pages.adjust(None)?;
    assert_eq!(pages.frames.len(), 1);
    assert_eq!(pages.stats().writes, 8);
    for p in 1..10 {
        assert_eq!(pages.page(p)?[0], p as u32);
    }
    assert_eq!(pages.page(0)?[0], u32::MAX);
    drop(pages);
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    assert_eq!(budget.usage(Resource::Scratch(0))?.reserved_bytes, 0);
    fs::remove_dir(root)?;
    Ok(())
}

#[test]
fn partial_warm_set_fits_whole_frames_and_preserves_tail() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let layout = PageLayout::<f64>::fit(12 * PAGE_NODES + 1, 1 << 20)?;
    let desired = layout.minimum_bytes() + 3 * f64::PAGE_BYTES;
    let budget = ResourceBudget::new(
        "rank",
        [
            (Resource::Host, ((desired - 1) * 5).div_ceil(4)),
            (Resource::Scratch(0), layout.scratch_bytes()),
        ],
    );
    let mut quota = budget.reserve(&[
        (Resource::Host, layout.minimum_bytes()),
        (Resource::Scratch(0), layout.scratch_bytes()),
    ])?;
    let mut pages = VertexPages::new(layout, 0.0, &root, &mut quota)?;
    assert_eq!(pages.frames.len(), 3);
    assert_eq!(
        budget.usage(Resource::Host)?.reserved_bytes,
        desired - f64::PAGE_BYTES
    );
    pages.page_mut(12)?[0] = 0.25;
    pages.adjust(Some(free_for_deficit(&budget, 1)?))?;
    assert_eq!(pages.frames.len(), 2);
    assert_eq!(pages.stats().writes, 0);
    assert_eq!(pages.page(12)?, &[0.25]);
    drop(pages);
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    assert_eq!(budget.usage(Resource::Scratch(0))?.reserved_bytes, 0);
    fs::remove_dir(root)?;
    Ok(())
}

#[test]
fn pressure_write_failure_keeps_last_dirty_frame_and_quota() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let blocker = root.join("foreign");
    fs::write(&blocker, b"keep")?;
    let (mut pages, budget) = open(&blocker, 3 * PAGE_NODES, 1 << 18)?;
    for p in 0..3 {
        pages.page_mut(p)?[7] = p as u32;
    }
    let before = budget.usage(Resource::Host)?;
    assert!(pages.adjust(Some(free_for_deficit(&budget, 1)?)).is_err());
    assert_eq!(budget.usage(Resource::Host)?, before);
    assert_eq!(pages.stats().pressure_releases, 0);
    for p in 0..3 {
        assert_eq!(pages.page(p)?[7], p as u32);
    }
    drop(pages);
    assert_eq!(fs::read(&blocker)?, b"keep");
    fs::remove_file(blocker)?;
    fs::remove_dir(root)?;
    Ok(())
}

#[test]
fn concurrent_graph_reader_yields_optional_memory_before_dirty_vertex_state() -> Result<()> {
    use crate::{CsrGraph, DiskGraphCatalog, catalog::ChunkWindow, export_graph_ipc};
    use std::sync::mpsc::sync_channel;

    let root = staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("snapshot");
    let (mut pages, budget) = open(&root, 4 * PAGE_NODES, 1 << 17)?;
    for page in 0..4 {
        pages.page_mut(page)?[0] = page as u32;
    }
    let graph = CsrGraph::from_edges(Some(3), &[(0, 1, 2.), (1, 2, 3.), (2, 0, 4.)], true)?;
    export_graph_ipc(&graph, &prefix)?;
    let base = graph.estimated_heap_bytes();
    let graph = graph.retain_import_quota(budget.reserve(&[(Resource::Host, base)])?)?;
    let pinned = graph.incoming_csc()?;
    let index = Arc::downgrade(&pinned);
    let catalog = DiskGraphCatalog::scan_ipc(&prefix, 1)?;
    let stopped = || Error::Internal("reader stopped during pressure test".into());
    std::thread::scope(|threads| -> Result<()> {
        let (ready, started) = sync_channel(0);
        let (resume, released) = sync_channel(0);
        let worker = Arc::clone(&budget);
        let reader = threads.spawn(move || -> Result<()> {
            let budget = worker;
            let _minimum = budget.reserve(&[(Resource::Host, catalog.single_window_bytes()?)])?;
            let mut window = ChunkWindow::new(&catalog, &budget, PAGE_BYTES);
            let initial = budget.usage(Resource::Host)?.reserved_bytes;
            window.row(0)?;
            let (ids, weights) = window.row(1)?;
            let cached = budget.usage(Resource::Host)?.reserved_bytes - initial;
            ready.send(cached).map_err(|_| stopped())?;
            released.recv().map_err(|_| stopped())?;
            assert_eq!(ids, [2]);
            assert_eq!(weights, [3.]);
            assert_eq!(window.stats().pressure_releases, 1);
            Ok(())
        });
        let cached = started.recv().map_err(|_| stopped())?;
        assert!(cached > 0);
        pages.adjust(Some(free_for_deficit(&budget, cached)?))?;
        assert_eq!(pages.stats().writes, 0);
        assert_eq!(pages.frames.len(), 4);
        assert!(index.upgrade().is_some());
        resume.send(()).map_err(|_| stopped())?;
        reader.join().map_err(|_| stopped())??;
        Ok(())
    })?;
    // The pinned incoming index is not reclaimable even when no rows remain.
    pages.adjust(Some(free_for_deficit(&budget, 1)?))?;
    assert_eq!(pages.stats().writes, 1);
    assert_eq!(pages.frames.len(), 3);
    drop(pinned);
    pages.adjust(Some(free_for_deficit(&budget, 1)?))?;
    assert!(index.upgrade().is_none());
    assert_eq!(pages.stats().writes, 1);
    assert_eq!(pages.frames.len(), 3);
    for page in 0..4 {
        assert_eq!(pages.page(page)?[0], page as u32);
    }
    drop((pages, graph));
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    assert_eq!(budget.usage(Resource::Scratch(0))?.reserved_bytes, 0);
    fs::remove_dir_all(root)?;
    Ok(())
}
