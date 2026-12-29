#![allow(clippy::unwrap_used)]
use super::*;

#[test]
fn incomplete_or_unexpected_columns_are_never_installed() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    {
        let stage = FileStage::new(&root.join("out"))?;
        write_new(&stage.path().join("edges.arrow"), b"partial")?;
        assert!(
            stage
                .publish(&[("edges.arrow", true), ("indptr.arrow", true)])
                .is_err()
        );
        assert!(stage.publish(&[("edges.arrow", false)]).is_err());
        assert!(!root.join("out.edges.arrow").exists());
    }
    fs::remove_dir(root)?;
    Ok(())
}

#[test]
fn aborted_scans_never_publish_and_cannot_clean_a_foreign_directory() {
    let root = staging_dir(&std::env::temp_dir()).unwrap();
    let note = root.join("user.txt");
    write_new(&note, b"preserve").unwrap();
    let key = Fingerprint::new("test").finish();
    let path = root.join(format!("tg-{key}"));
    let mount = |dir: &Path| -> Result<Vec<u8>> { Ok(fs::read(dir.join("block"))?) };
    for kind in [io::ErrorKind::StorageFull, io::ErrorKind::Interrupted] {
        let result = scan_cache(
            &root,
            &key,
            &CancellationToken::default(),
            |dir| {
                write_new(&dir.join("block"), b"partial")?;
                Err(io::Error::from(kind).into())
            },
            mount,
        );
        assert!(matches!(result,Err(Error::Io(e)) if e.kind()==kind));
        assert!(!path.join("data").exists());
        assert_eq!(fs::read_dir(&path).unwrap().count(), 2);
        assert_eq!(fs::read(&note).unwrap(), b"preserve");
    }
    let result = scan_cache(
        &root,
        &key,
        &CancellationToken::default(),
        |dir| write_new(&dir.join("block"), b"complete"),
        mount,
    )
    .unwrap();
    assert_eq!(result, b"complete");
    fs::write(path.join("owner"), b"other").unwrap();
    assert!(
        scan_cache(
            &root,
            &key,
            &CancellationToken::default(),
            |_| panic!("must reject foreign directory"),
            mount
        )
        .is_err()
    );
    assert_eq!(fs::read(path.join("data/block")).unwrap(), b"complete");
    assert_eq!(fs::read(note).unwrap(), b"preserve");
    fs::remove_dir_all(root).unwrap();
}

#[cfg(any(unix, windows))]
#[test]
fn linked_scan_root_is_rejected_before_writing() {
    let root = staging_dir(&std::env::temp_dir()).unwrap();
    let outside = staging_dir(&std::env::temp_dir()).unwrap();
    write_new(&outside.join("sentinel"), b"keep").unwrap();
    let link = root.join("alias");
    link_dir(&link, &outside);
    let key = Fingerprint::new("linked").finish();
    assert!(matches!(
        WorkDir::acquire(&link.join("child"), &key),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(fs::read_dir(&outside).unwrap().count(), 1);
    assert_eq!(fs::read(outside.join("sentinel")).unwrap(), b"keep");
    #[cfg(windows)]
    fs::remove_dir(&link).unwrap();
    #[cfg(unix)]
    fs::remove_file(&link).unwrap();
    fs::remove_dir(root).unwrap();
    fs::remove_dir_all(outside).unwrap();
}

#[cfg(any(unix, windows))]
fn link_dir(link: &Path, outside: &Path) {
    #[cfg(unix)]
    std::os::unix::fs::symlink(outside, link).unwrap();
    #[cfg(windows)]
    {
        // A junction exercises reparse-point checks without symlink privileges.
        let status = std::process::Command::new("powershell.exe")
            .args(["-NoProfile","-NonInteractive","-Command",
                "New-Item -ItemType Junction -Path $env:TG_TEST_LINK -Target $env:TG_TEST_TARGET -ErrorAction Stop | Out-Null"])
            .env("TG_TEST_LINK",link).env("TG_TEST_TARGET",outside).status().unwrap();
        assert!(status.success());
    }
}

#[cfg(any(unix, windows))]
#[test]
fn cancelled_or_full_cache_preserves_neighbors_and_mounted_readers() -> Result<()> {
    use crate::{CsvEdgeOpts, ProbeLimits, probe_csv, read_csv_lazy};
    let root = staging_dir(&std::env::temp_dir())?;
    let outside = staging_dir(&std::env::temp_dir())?;
    let input = root.join("edges.csv");
    let cache = root.join("cache");
    let other = cache.join("other-job");
    let link = cache.join("outside");
    fs::create_dir_all(&other)?;
    write_new(&cache.join("user"), b"owner data")?;
    write_new(&other.join("marker"), b"other job")?;
    write_new(&outside.join("sentinel"), b"do not change")?;
    link_dir(&link, &outside);

    let opts = CsvEdgeOpts::new()
        .with_directed(true)
        .with_chunk_nodes(1)
        .with_cache_dir(&cache);
    let probe = || probe_csv(&input, &opts, ProbeLimits::complete(4096));
    fs::write(&input, "u,v,w\na,b,1\n")?;
    let first = probe()?;
    let previous = read_csv_lazy(&input, &opts, &first)?;
    let verify = |jobs| -> Result<()> {
        assert_eq!(fs::read_dir(&cache)?.count(), 3 + jobs);
        assert_eq!(fs::read(cache.join("user"))?, b"owner data");
        assert_eq!(fs::read_dir(&other)?.count(), 1);
        assert_eq!(fs::read(other.join("marker"))?, b"other job");
        assert_eq!(fs::read_dir(&outside)?.count(), 1);
        assert_eq!(fs::read(outside.join("sentinel"))?, b"do not change");
        assert!(is_link(&fs::symlink_metadata(&link)?));
        assert_eq!(previous.read_chunk(0)?.weights, [1.]);
        Ok(())
    };
    verify(1usize)?;
    fs::write(&input, "u,v,w\na,b,9\n")?;
    let updated = probe()?;
    let key = updated.source_version.as_deref().unwrap();
    let job = cache.join(format!("tg-{key}"));
    let cancel = CancellationToken::default();
    // Simulate a short disk write, then cancel after the last stage validation.
    // Neither event can install an incomplete data directory.
    let result = scan_cache(
        &cache,
        key,
        &cancel,
        |stage| {
            write_new(&stage.join("part"), b"partial")?;
            Err(io::Error::from(io::ErrorKind::StorageFull).into())
        },
        |_| -> Result<()> { panic!("must not mount partial output") },
    );
    assert!(matches!(result, Err(Error::Io(e)) if e.kind()==io::ErrorKind::StorageFull));
    assert_eq!(fs::read_dir(&job)?.count(), 2);
    verify(2)?;
    let result = scan_cache(
        &cache,
        key,
        &cancel,
        |stage| write_new(&stage.join("part"), b"valid"),
        |stage| {
            assert_eq!(fs::read(stage.join("part"))?, b"valid");
            cancel.cancel();
            Ok(())
        },
    );
    assert!(matches!(result, Err(Error::Cancelled)));
    assert!(!job.join("data").try_exists()?);
    assert_eq!(fs::read_dir(&job)?.count(), 2);
    verify(2)?;

    let ready = std::sync::Barrier::new(5);
    std::thread::scope(|scope| -> Result<()> {
        let workers: Vec<_> = (0..5)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    ready.wait();
                    let current = read_csv_lazy(&input, &opts, &updated)?;
                    assert_eq!(current.read_chunk(0)?.weights, [9.]);
                    assert_ne!(current.backing_path(), previous.backing_path());
                    verify(2)
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap()?;
        }
        Ok(())
    })?;
    verify(2)?;
    drop(previous);
    #[cfg(windows)]
    fs::remove_dir(&link)?;
    #[cfg(unix)]
    fs::remove_file(&link)?;
    fs::remove_dir_all(root)?;
    fs::remove_dir_all(outside)?;
    Ok(())
}

#[test]
fn a_waiter_can_cancel_while_the_publisher_still_owns_the_job() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let key = Fingerprint::new("waiting").finish();
    let publisher = WorkDir::acquire(&root, &key)?;
    let cancel = CancellationToken::default();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let result = scan_cache(
                &root,
                &key,
                &cancel,
                |_| panic!("writer is locked"),
                |_| Ok(()),
            );
            tx.send(result).unwrap();
        });
        assert!(matches!(
            rx.recv_timeout(std::time::Duration::from_millis(50)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ));
        cancel.cancel();
        let result = rx.recv_timeout(std::time::Duration::from_secs(5));
        drop(publisher);
        assert!(matches!(result, Ok(Err(Error::Cancelled))));
    });
    fs::remove_dir_all(root)?;
    Ok(())
}
