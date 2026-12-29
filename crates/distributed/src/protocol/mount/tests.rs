use super::*;
use crate::protocol::{OP_MOUNT, OP_RELEASE_JOB, RESP_OK};
use std::fs;
use tg_backend::Engine;
use tg_core::{CsrGraph, artifact::staging_dir, export_graph_graphar};

#[test]
fn mount_is_explicit_and_cannot_escape_by_path_or_uri() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let counts = MountCounters::default();
    let policy = WorkerStorage::new(Some(&root), vec!["memory://permitted/graph".into()])?;
    for bad in [
        "", ".", "..", "C:graph", "C:/graph", "/root", "a/b", "a\\b", "a.", "x ", "bad\0",
    ] {
        assert!(policy.local_path(&[bad.to_owned()], true).is_err(), "{bad}");
    }
    assert!(policy.local_path(&[], true).is_err());
    assert!(WorkerStorage::new(None, vec!["file:///graph".into()]).is_err());
    assert!(WorkerStorage::new(None, vec!["https://host/graph?token=value".into()]).is_err());
    let object = Source::Object {
        uri: "memory://permitted/graph2".into(),
    };
    assert!(matches!(
        policy.build(8, &object.encode(8, 0, 1)?, &counts),
        Err(Error::InvalidArgument(_))
    ));
    assert!(policy.build(8, &object.encode(9, 0, 1)?, &counts).is_err());
    assert!(policy.build(8, &object.encode(8, 1, 1)?, &counts).is_err());
    assert!(
        policy
            .build(8, &[0; MAX_REQUEST_BYTES + 1], &counts)
            .is_err()
    );
    assert_eq!(counts.chunks.load(Ordering::Relaxed), 0);
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(std::env::temp_dir(), root.join("other"))?;
        assert!(
            policy
                .local_path(&["other".into(), "graph".into()], true)
                .is_err()
        );
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn cancellation_and_auth_rejection_never_publish_a_mount() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let graph = CsrGraph::new(3, vec![0, 1, 2, 2], vec![1, 2], vec![1., 3.])?;
    let dir = root.join("shared");
    export_graph_graphar(&graph, &dir, 2)?;
    let src = Source::shared(&directory(&root)?, &DiskGraphCatalog::scan_graphar(&dir)?)?;
    let raw = src.encode(51, 0, 2)?;
    assert!(
        WorkerStorage::default()
            .build(51, &raw, &MountCounters::default())
            .is_err()
    );
    let worker = WorkerState::new(Engine::Cpu, None)
        .with_storage(WorkerStorage::new(Some(&root), Vec::new())?);
    let prepared = worker.prepare_mount(51, Payload::admit(raw.clone().into())?)?;
    drop(prepared);
    assert_eq!(
        worker.mount_stats(),
        MountStats {
            chunks: 4,
            decoded_bytes: 112,
            ..Default::default()
        }
    );
    assert_eq!(worker.installed_partitions()?, 0);
    let (code, data) = worker.dispatch_frame(OP_MOUNT, 51, raw.clone().into())?;
    assert_eq!(code, RESP_OK);
    let mut receipt = ShardMeta::decode(&data, 51, 0, 2)?;
    src.verify(std::slice::from_ref(&receipt))?;
    receipt.snapshot = Some("c".repeat(64));
    assert!(src.verify(&[receipt]).is_err());
    assert_eq!(worker.dispatch_frame(OP_MOUNT, 51, raw.into())?.1, data);
    assert_eq!(worker.installed_partitions()?, 1);
    worker.dispatch_frame(OP_RELEASE_JOB, 51, bytes::Bytes::new())?;
    assert_eq!(worker.installed_partitions()?, 0);
    fs::remove_dir_all(root)?;
    Ok(())
}
