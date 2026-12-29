//! Exit without running destructors. The parent reopens the workspace after
//! each crash to check both lock recovery and visibility of the commit record.
use super::*;
use std::process::Command;

const ROOT: &str = "TG_TEST_CHECKPOINT_CHILD_ROOT";
const EXIT_AT: &str = "TG_TEST_CHECKPOINT_EXIT_AT";
const CRASH: i32 = 73;
const PREFIX_BYTES: usize = 128;

/// The crash point is inside an actual Arrow writer. Its footer is never
/// written and no Rust destructor can flush the rest of the IPC stream.
pub(super) fn interruptible(file: fs::File, suffix: &str) -> impl std::io::Write + use<> {
    use std::io::{self, Write};
    struct PartialFile {
        file: fs::File,
        remaining: usize,
    }
    impl Write for PartialFile {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            let count = self.remaining.min(data.len());
            self.file.write_all(&data[..count])?;
            self.remaining -= count;
            if self.remaining == 0 {
                self.file.sync_all()?;
                std::process::exit(CRASH);
            }
            Ok(count)
        }
        fn flush(&mut self) -> io::Result<()> {
            self.file.flush()
        }
    }
    let remaining =
        if std::env::var_os(ROOT).is_some() && std::env::var(EXIT_AT).as_deref() == Ok(suffix) {
            PREFIX_BYTES
        } else {
            usize::MAX
        };
    PartialFile { file, remaining }
}

pub(super) fn exit_at(stage: &str) {
    if std::env::var_os(ROOT).is_some() && std::env::var(EXIT_AT).as_deref() == Ok(stage) {
        std::process::exit(CRASH);
    }
}

fn checkpoints(root: &Path) -> Result<Checkpoints> {
    let job = Fingerprint::new("checkpoint-crash-test").finish();
    Ok(Checkpoints {
        work: staging::acquire(root, &job)?,
        job,
        total_nodes: 4,
        tile_nodes: 2,
        top_k: 1,
    })
}

fn tile(weight: f32) -> Result<CsrGraph> {
    CsrGraph::new_tile(2, vec![0, 1, 2], vec![3, 2], vec![weight, weight])
}

#[test]
fn interrupted_publication() -> Result<()> {
    if let Some(root) = std::env::var_os(ROOT) {
        let writer = checkpoints(Path::new(&root))?;
        writer.publish(0, &tile(2.)?)?;
        panic!("child did not reach the requested exit point");
    }

    for previous in [false, true] {
        for phase in [
            "indptr.arrow",
            "edges.arrow",
            "staged",
            "installed",
            "committed",
        ] {
            let root = staging_dir(&std::env::temp_dir())?;
            let cp = checkpoints(&root)?;
            cp.publish(1, &tile(3.)?)?;
            let neighbor = fs::read(cp.marker(1))?;
            let original = if previous {
                cp.publish(0, &tile(1.)?)?;
                cp.load(0)?
            } else {
                None
            };
            let job_dir = cp.work.path().to_owned();
            drop(cp);

            let status = Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "checkpoint::tests::interrupted_publication",
                    "--nocapture",
                ])
                .env(ROOT, &root)
                .env(EXIT_AT, phase)
                .status()?;
            assert_eq!(status.code(), Some(CRASH), "phase={phase}");

            if phase.ends_with(".arrow") {
                let mut partial_files = 0;
                for entry in fs::read_dir(&job_dir)? {
                    let entry = entry?;
                    if entry.file_name().to_string_lossy().starts_with(".stage-") {
                        let file = entry.path().join("tile").with_extension(phase);
                        assert_eq!(file.metadata()?.len(), PREFIX_BYTES as u64);
                        assert!(!entry.path().join("commit.tmp").try_exists()?);
                        partial_files += 1;
                    }
                }
                assert_eq!(partial_files, 1);
            }
            let cp = checkpoints(&root)?;
            for entry in fs::read_dir(&job_dir)? {
                assert!(!entry?.file_name().to_string_lossy().starts_with(".stage-"));
            }
            let visible = cp.load(0)?;
            let expected = if phase == "committed" {
                Some(2.)
            } else if previous {
                Some(1.)
            } else {
                None
            };
            assert_eq!(
                visible.as_ref().map(|t| t.weights[0]),
                expected,
                "phase={phase}"
            );
            if let Some(old) = original.as_ref() {
                assert_eq!(old.weights[0], 1.);
            }
            if visible.is_none() {
                cp.publish(0, &tile(2.)?)?;
                assert_eq!(cp.load(0)?.map(|t| t.weights[0]), Some(2.));
            }
            assert_eq!(fs::read(cp.marker(1))?, neighbor);
            assert_eq!(cp.load(1)?.map(|t| t.weights[0]), Some(3.));
            drop((original, visible, cp));
            fs::remove_dir_all(root)?;
        }
    }
    Ok(())
}

#[test]
fn recovery_never_claims_foreign_files() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let cp = checkpoints(&root)?;
    let unknown = staging_dir(cp.work.path())?;
    let wrong = staging::create(&cp.work, "other-job")?;
    let occupied = staging::create(&cp.work, &cp.job)?;
    let abandoned = staging::create(&cp.work, &cp.job)?;
    for stage in [&unknown, &wrong, &occupied, &abandoned] {
        write_new(&stage.join(FILES[0]), b"partial")?;
    }
    write_new(&occupied.join("unrelated"), b"preserve")?;
    cp.publish(0, &tile(1.)?)?;
    let original = cp.load(0)?;
    let installed = cp.generation(0, 0);
    assert!(checkpoints(&root).is_err());
    assert!(abandoned.try_exists()?);
    drop(cp);
    let cp = checkpoints(&root)?;
    assert!(!abandoned.try_exists()?);
    for stage in [&unknown, &wrong, &occupied] {
        assert_eq!(fs::read(stage.join(FILES[0]))?, b"partial");
    }
    assert_eq!(fs::read(occupied.join("unrelated"))?, b"preserve");
    cp.publish(0, &tile(2.)?)?;
    assert!(installed.join(FILES[0]).try_exists()?);
    assert_eq!(original.as_ref().map(|t| t.weights[0]), Some(1.));
    assert_eq!(cp.load(0)?.map(|t| t.weights[0]), Some(2.));
    drop(cp);
    fs::remove_dir_all(root)?;
    Ok(())
}
