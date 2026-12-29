use super::*;
use crate::{
    Resource::{Host, Scratch},
    artifact::staging_dir,
};
use std::{
    fs,
    io::{Seek, SeekFrom},
};

const SIZE: usize = 4096;

struct TestBlock(Vec<u8>);
impl SpillBlock for TestBlock {
    type Layout = usize;
    fn layout(&self) -> usize {
        self.0.len()
    }
    fn bytes(&self) -> usize {
        self.0.len()
    }
    fn write(&self, dst: &mut impl Write) -> Result<()> {
        if self.0[0] == 255 {
            dst.write_all(&self.0[..8])?;
            return Err(Error::Io(std::io::Error::other("injected short write")));
        }
        dst.write_all(&self.0)?;
        Ok(())
    }
    fn read(layout: usize, src: &mut impl Read) -> Result<Self> {
        let mut data = vec![0; layout];
        src.read_exact(&mut data)?;
        Ok(Self(data))
    }
}

fn setup(root: &Path, values: &[u8]) -> Result<BlockStore<TestBlock>> {
    let budget = ResourceBudget::new("blocks", [(Host, 64 * SIZE), (Scratch(0), 8 * SIZE)]);
    let mut blocks = BlockStore::new(values.len(), root, &budget, Arc::default())?;
    let data = values.iter().map(|&v| TestBlock(vec![v; SIZE])).collect();
    blocks.append(data, budget.reserve(&[(Host, SIZE * values.len())])?)?;
    Ok(blocks)
}

#[test]
fn pressure_reclaims_decoded_rows_then_csc_before_spilling() -> Result<()> {
    use crate::{
        CsrGraph,
        catalog::{ChunkWindow, DiskGraphCatalog},
        export_graph_ipc,
    };
    let root = staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("snapshot");
    let budget = ResourceBudget::new("mixed", [(Host, 128 << 20), (Scratch(0), SIZE)]);
    {
        let mut blocks = BlockStore::new(1, &root, &budget, Arc::default())?;
        blocks.append(
            vec![TestBlock(vec![13; SIZE])],
            budget.reserve(&[(Host, SIZE)])?,
        )?;
        let csr = CsrGraph::from_edges(Some(3), &[(0, 1, 2.), (1, 2, 3.), (2, 0, 4.)], true)?;
        export_graph_ipc(&csr, &prefix)?;
        let base = csr.estimated_heap_bytes();
        let csr = csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?;
        let index_bytes = csr.incoming_csc_bytes()?;
        let index = Arc::downgrade(&csr.incoming_csc()?);
        let disk = DiskGraphCatalog::scan_ipc(&prefix, 1)?;
        let _window = budget.reserve(&[(Host, disk.single_window_bytes()?)])?;
        let mut rows = ChunkWindow::new(&disk, &budget, SIZE);
        let before = budget.usage(Host)?.reserved_bytes;
        rows.row(0)?;
        let (ids, weights) = rows.row(1)?;
        let usage = budget.usage(Host)?;
        let cache_bytes = usage.reserved_bytes - before;
        assert!(cache_bytes > 0);
        let free = usage
            .available_bytes(Some(usize::MAX))
            .ok_or_else(mismatch)?;
        assert_eq!(
            budget.plannable_host_bytes(Some(usize::MAX))?,
            Some(free + cache_bytes + index_bytes + SIZE)
        );
        assert_eq!(blocks.pool.io.stats().writes, 0);
        let mut other = budget.reserve(&[(Host, free + cache_bytes)])?;
        assert!(index.upgrade().is_some());
        assert_eq!(blocks.pool.io.stats().writes, 0);
        other.grow(&[(Host, index_bytes)])?;
        assert!(index.upgrade().is_none());
        assert_eq!(blocks.pool.io.stats().writes, 0);
        other.grow(&[(Host, 1)])?;
        assert_eq!(blocks.pool.io.stats().writes, 1);
        assert_eq!(ids, [2]);
        assert_eq!(weights, [3.]);
        assert_eq!(rows.stats().pressure_releases, 1);
        drop(other);
        assert_eq!(blocks.pin(0)?.0.block.0, vec![13; SIZE]);
    }
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn pin_survives_competing_job_and_repeated_eviction_reuses_extent() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let mut blocks = setup(&root, &[11, 22, 33, 44])?;
    let io = Arc::clone(&blocks.pool.io);
    let budget = Arc::clone(&blocks.budget);
    let anchor = blocks.pin(0)?;
    assert_eq!(fs::read_dir(&root)?.count(), 0);
    let available = budget
        .usage(Host)?
        .available_bytes(Some(usize::MAX))
        .ok_or_else(mismatch)?;
    let other = std::thread::scope(|s| {
        s.spawn(|| budget.reserve(&[(Host, available + 3 * SIZE)]))
            .join()
    })
    .map_err(|_| mismatch())??;
    assert_eq!(anchor.0.block.0, vec![11; SIZE]);
    assert_eq!(io.stats().writes, 3);
    assert!(matches!(
        blocks.pin(1),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    drop(other);
    assert_eq!(blocks.pin(1)?.0.block.0, vec![22; SIZE]);
    assert_eq!(blocks.pool.release_idle(SIZE)?, SIZE);
    assert_eq!(io.stats().writes, 3);
    assert_eq!(blocks.pin(1)?.0.block.0, vec![22; SIZE]);
    assert_eq!((io.stats().reads, io.stats().evictions), (2, 4));
    drop(blocks);
    assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
    assert_eq!(budget.usage(Host)?.resident_bytes, SIZE);
    drop(anchor);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    fs::remove_dir(root)?;
    Ok(())
}

#[test]
fn scratch_denial_and_short_write_preserve_resident_copy() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let mut blocks = setup(&root, &[9, 255])?;
    blocks.budget.set_limit(Scratch(0), Some(SIZE - 1))?;
    assert!(matches!(
        blocks.pool.release_idle(1),
        Err(Error::BudgetExceeded {
            resource: Scratch(0),
            ..
        })
    ));
    assert_eq!(fs::read_dir(&root)?.count(), 0);
    assert_eq!(blocks.pin(0)?.0.block.0, vec![9; SIZE]);
    blocks.budget.set_limit(Scratch(0), Some(2 * SIZE))?;
    assert!(matches!(
        blocks.pool.release_idle(2 * SIZE),
        Err(Error::Io(_))
    ));
    assert_eq!(blocks.pool.io.stats().writes, 1);
    assert_eq!(blocks.budget.usage(Scratch(0))?.reserved_bytes, SIZE);
    assert_eq!(blocks.pin(1)?.0.block.0, vec![255; SIZE]);
    assert_eq!(blocks.pin(0)?.0.block.0, vec![9; SIZE]);
    drop(blocks);
    fs::remove_dir(root)?;
    Ok(())
}

#[test]
fn corrupted_and_truncated_blocks_are_never_promoted() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let mut blocks = setup(&root, &[1, 2])?;
    blocks.pool.release_idle(2 * SIZE)?;
    let stage = fs::read_dir(&root)?.next().ok_or_else(mismatch)??.path();
    let mut file = fs::OpenOptions::new()
        .write(true)
        .open(stage.join("state"))?;
    file.seek(SeekFrom::Start(12))?;
    file.write_all(&[0])?;
    file.set_len(SIZE as u64 + 5)?;
    drop(file);
    for _ in 0..2 {
        assert!(matches!(blocks.pin(0), Err(Error::InvalidArgument(m)) if m.contains("checksum")));
        assert!(matches!(blocks.pin(1), Err(Error::Io(_))));
    }
    assert_eq!(blocks.pool.io.stats().reads, 0);
    assert_eq!(blocks.budget.usage(Host)?.resident_bytes, 0);
    drop(blocks);
    fs::remove_dir(root)?;
    Ok(())
}

#[test]
fn impossible_joint_request_does_not_spill_other_jobs() -> Result<()> {
    use crate::Resource::{Device, Flight};
    let root = staging_dir(&std::env::temp_dir())?;
    let mut blocks = setup(&root, &[11, 22])?;
    let budget = Arc::clone(&blocks.budget);
    budget.set_limit(Device(3), Some(100))?;
    budget.set_limit(Flight, Some(80))?;
    let host = budget.usage(Host)?;
    let free = host
        .available_bytes(Some(usize::MAX))
        .ok_or_else(mismatch)?;
    for (resource, ceiling) in [
        (Device(3), Some(80)),
        (Device(4), None),
        (Scratch(0), Some(8 * SIZE)),
        (Flight, Some(80)),
    ] {
        let size = ceiling.unwrap_or(0) + 1;
        let before = budget.usage(resource)?;
        assert!(matches!(
            budget.reserve(&[(Host, free + 1), (resource, size)]),
            Err(Error::BudgetExceeded {worker,resource:which,requested_bytes,available_bytes})
                if worker=="blocks" && resource==which && requested_bytes==size && available_bytes==ceiling
        ));
        assert_eq!(budget.usage(resource)?, before);
    }
    // The administrative quota would allow a retry. Live host capacity
    // cannot fit this request even after evicting both blocks.
    assert!(matches!(
        budget.reserve_measured(&[(Host, free + 1)], || [(Host, SIZE)]),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(budget.usage(Host)?, host);
    assert_eq!(blocks.pool.io.stats().writes, 0);
    assert_eq!(fs::read_dir(&root)?.count(), 0);
    assert_eq!(blocks.pin(1)?.0.block.0[0], 22);
    // A request at the device limit and one host byte over still succeeds
    // after spilling the minimum number of blocks.
    let admitted = budget.reserve(&[(Host, free + 1), (Device(3), 80)])?;
    assert_eq!(budget.usage(Device(3))?.reserved_bytes, 80);
    assert_eq!(blocks.pool.io.stats().writes, 1);
    drop(admitted);
    drop(blocks);
    for resource in [Host, Device(3), Scratch(0)] {
        assert_eq!(budget.usage(resource)?.reserved_bytes, 0);
    }
    fs::remove_dir(root)?;
    Ok(())
}
