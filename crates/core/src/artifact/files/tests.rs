use super::*;
use crate::{
    CsrGraph, DiskGraphCatalog, artifact::staging_dir, export_graph_ipc, storage::ipc_files,
};
use std::{cell::Cell, io, process::Command};

// Use real Arrow files. Even a fully written edge column is unusable until
// the matching index has been published.
fn prepare(root: &Path) -> Result<FileStage> {
    let base = root.join("base");
    let stage = FileStage::new(&root.join("next"))?;
    for name in ["edges.arrow", "indptr.arrow"] {
        fs::copy(base.with_extension(name), stage.path().join(name))?;
    }
    Ok(stage)
}

fn fixture() -> Result<PathBuf> {
    let root = staging_dir(&std::env::temp_dir())?;
    export_graph_ipc(
        &CsrGraph::from_edges(Some(3), &[(0, 1, 2.), (1, 2, 3.)], true)?,
        &root.join("base"),
    )?;
    Ok(root)
}

#[test]
fn failed_publication_rolls_back_only_its_links() -> Result<()> {
    let root = fixture()?;
    let output = root.join("next");
    let columns = ipc_files(false, false, false, false, false);
    let edges = output.with_extension("edges.arrow");
    let index = output.with_extension("indptr.arrow");
    let stage = prepare(&root)?;
    let cancel = CancellationToken::default();
    let full = stage.publish_with_sync(&columns, None, |_| {
        assert!(edges.try_exists()? && !index.try_exists()?);
        Err(io::Error::from(io::ErrorKind::StorageFull).into())
    });
    assert!(matches!(full, Err(Error::Io(e)) if e.kind() == io::ErrorKind::StorageFull));
    assert!(!edges.try_exists()? && !index.try_exists()?);
    let aborted = stage.publish_with_sync(&columns, Some(&cancel), |_| {
        cancel.cancel();
        Ok(())
    });
    assert!(matches!(aborted, Err(Error::Cancelled)));
    assert!(!edges.try_exists()? && !index.try_exists()?);

    // A competing file at the commit name belongs to somebody else.
    let conflict =
        stage.publish_with_sync(&columns, None, |_| super::super::write_new(&index, b"keep"));
    assert!(matches!(conflict, Err(Error::Io(e)) if e.kind() == io::ErrorKind::AlreadyExists));
    assert!(!edges.try_exists()?);
    assert_eq!(fs::read(index)?, b"keep");
    assert_eq!(
        DiskGraphCatalog::scan_ipc(&root.join("base"), 1)?.num_edges,
        2
    );
    drop(stage);
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn final_flush_failure_keeps_the_readable_generation() -> Result<()> {
    let root = fixture()?;
    let columns = ipc_files(false, false, false, false, false);
    let flushed = Cell::new(false);
    let published = prepare(&root)?.publish_with_sync(&columns, None, |parent| {
        if flushed.replace(true) {
            return Err(io::Error::from(io::ErrorKind::StorageFull).into());
        }
        sync_directory(parent)
    });
    assert!(matches!(published, Err(Error::Io(e)) if e.kind() == io::ErrorKind::StorageFull));
    assert_eq!(
        DiskGraphCatalog::scan_ipc(&root.join("next"), 1)?.num_edges,
        2
    );
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn interrupted_publisher_cannot_expose_an_incomplete_generation() -> Result<()> {
    const CHILD: &str = "TG_TEST_IPC_EXIT_BEFORE_INDEX";
    const ABORT: i32 = 83;
    let columns = ipc_files(false, false, false, false, false);
    if let Some(dir) = std::env::var_os(CHILD) {
        // Leave the staging directory behind as a process crash would.
        return prepare(Path::new(&dir))?.publish_with_sync(&columns, None, |parent| {
            sync_directory(parent)?;
            std::process::exit(ABORT)
        });
    }
    let root = fixture()?;
    let status = Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            "artifact::files::tests::interrupted_publisher_cannot_expose_an_incomplete_generation",
        ])
        .env(CHILD, &root)
        .status()?;
    assert_eq!(status.code(), Some(ABORT));
    let next = root.join("next");
    assert!(next.with_extension("edges.arrow").try_exists()?);
    assert!(!next.with_extension("indptr.arrow").try_exists()?);
    assert!(DiskGraphCatalog::scan_ipc(&next, 1).is_err());
    assert!(FileStage::preflight(&next, &columns).is_err());
    let base = DiskGraphCatalog::scan_ipc(&root.join("base"), 1)?;
    let retry = root.join("retry");
    base.export_ipc(&retry)?;
    assert_eq!(DiskGraphCatalog::scan_ipc(&retry, 1)?.num_edges, 2);
    drop(base);
    fs::remove_dir_all(root)?;
    Ok(())
}
