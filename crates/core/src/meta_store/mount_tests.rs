use super::*;
use crate::{
    DiskGraphCatalog, SpaceManager, export_graph_graphar, export_graph_ipc, import_graph_edges,
};
use std::fs;

#[test]
fn failed_compaction_preserves_published_watermark() -> Result<()> {
    let root = crate::artifact::staging_dir(&std::env::temp_dir())?;
    let result = (|| -> Result<()> {
        let store = LocalMetaStore::open(&root.join("catalog.redb"))?;
        let manager = SpaceManager::new(root.join("spaces"), Some(store.clone()), 4, 60_000);
        let graph = import_graph_edges(Some(3), &[(0, 1, 2.)], true)?
            .with_node_names(Some(vec!["a".into(), "b".into(), "isolated".into()]))?;
        manager.mount_space("a", graph, 10, None, None)?;
        let space = manager.get_or_wake_space("a")?;
        let good = root.join("good");
        let (published, _) = space.compact(false, 0.5, 64, Some(&store), Some(&good))?;
        let before = store
            .get_watermark("a")?
            .ok_or_else(|| Error::Internal("missing watermark".into()))?;
        // A regular file cannot be used as the parent of an IPC snapshot.
        let blocked = root.join("occupied");
        fs::write(&blocked, b"keep")?;
        let target = blocked.join("new");
        assert!(
            space
                .compact(true, 0.25, 1, Some(&store), Some(&target))
                .is_err()
        );
        assert!(
            space
                .compact(true, 0.25, 1, Some(&store), Some(&good))
                .is_err()
        );
        assert_eq!(store.export_space_names("a")?, ["a", "b", "isolated"]);
        assert!(Arc::ptr_eq(&published, &space.load()));
        assert_eq!(fs::read(&blocked)?, b"keep");
        let after = store.get_watermark("a")?;
        drop(manager);
        drop(store);
        if after != Some(before.clone()) {
            return Err(Error::Internal(
                "failed IPC export changed the watermark".into(),
            ));
        }
        let reopened = LocalMetaStore::open(&root.join("catalog.redb"))?;
        assert_eq!(reopened.get_watermark("a")?, Some(before));
        let index = DiskGraphCatalog::scan_ipc(&good, 2)?;
        assert_eq!(index.read_chunk(0)?.indices, [1]);
        let next = root.join("reindexed");
        let (_, reindexed) = space.compact(true, 0.25, 1, Some(&reopened), Some(&next))?;
        assert!(reindexed);
        assert_eq!(reopened.export_space_names("a")?, ["a", "b"]);
        assert_eq!(
            reopened.get_watermark("a")?.and_then(|w| w.snapshot_path),
            Some(next.to_string_lossy().into_owned())
        );
        assert_eq!(index.num_nodes, 3);
        Ok(())
    })();
    fs::remove_dir_all(root)?;
    result
}

#[test]
fn failed_replacement_keeps_both_indexes_sequence_and_restart_state() -> Result<()> {
    let root = crate::artifact::staging_dir(&std::env::temp_dir())?;
    let store = LocalMetaStore::open(&root.join("catalog.redb"))?;
    let manager = SpaceManager::new(root.join("spaces"), Some(store.clone()), 4, 60_000);
    let numeric = import_graph_edges(Some(3), &[(0, 1, 2.)], true)?;
    let original =
        numeric
            .clone()
            .with_node_names(Some(vec!["one".into(), "two".into(), "three".into()]))?;
    manager.mount_space("a", original, 10, None, None)?;
    store.replace_space_dictionary("b", &["other".to_owned()])?;
    let manifest = StoredSpaceManifest {
        space_id: "a".into(),
        ipc_prefix: "old".into(),
        applied_seq: 10,
        num_nodes: 3,
        num_edges: 1,
        directed: true,
        updated_at_ms: 1,
    };
    store.save_space_manifest(&manifest)?;
    let named = numeric
        .clone()
        .with_node_names(Some(vec!["α".into(), "β".into(), "γ".into()]))?;
    let dir = root.join("gar");
    export_graph_graphar(&named, &dir, 2)?;
    let catalog = Arc::new(DiskGraphCatalog::scan_graphar(&dir)?);
    let names = dir.join("vertex/node/names.txt");
    for invalid in ["α\nβ\n", "α\nβ\nα\n", "α\nβ\nγ\nextra\n"] {
        fs::write(&names, invalid)?;
        assert!(
            manager
                .mount_disk_catalog("a", Arc::clone(&catalog), 20)
                .is_err()
        );
        assert_eq!(manager.space_info("a")?.applied_seq, 10);
        assert_eq!(store.get_watermark("a")?.map(|wm| wm.last_seq_id), Some(10));
        assert_eq!(store.export_space_names("a")?, ["one", "two", "three"]);
        assert_eq!(store.lookup_space_id("a", "two")?, Some(1));
        assert_eq!(store.lookup_space_id("a", "α")?, None);
        assert_eq!(
            store.list_space_manifests()?,
            std::slice::from_ref(&manifest)
        );
    }
    fs::write(&names, "α\r\nβ\r\nγ")?;
    manager.mount_disk_catalog("a", catalog, 20)?;
    assert!(store.list_space_manifests()?.is_empty());
    assert_eq!(store.export_space_names("a")?, ["α", "β", "γ"]);
    assert_eq!(store.lookup_space_id("a", "two")?, None);
    let prefix = root.join("mapped");
    export_graph_ipc(&named, &prefix)?;
    let mapped = Arc::new(DiskGraphCatalog::scan_ipc(&prefix, 1)?);
    manager.mount_disk_catalog("a", mapped, 30)?;
    assert_eq!(store.lookup_space_id("a", "γ")?, Some(2));
    assert_eq!(store.get_watermark("a")?.map(|wm| wm.last_seq_id), Some(30));
    manager.mount_space("a", numeric, 40, None, None)?;
    assert_eq!(store.num_space_nodes("a")?, 0);
    assert_eq!(store.lookup_space_id("a", "α")?, None);
    assert_eq!(store.export_space_names("b")?, ["other"]);
    drop(manager);
    drop(store);
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn hibernate_wake_and_republish_keep_complete_generations() -> Result<()> {
    let root = crate::artifact::staging_dir(&std::env::temp_dir())?;
    let result = (|| -> Result<()> {
        let store = LocalMetaStore::open(&root.join("catalog.redb"))?;
        let cache = root.join("spaces");
        let open = || SpaceManager::new(cache.clone(), Some(store.clone()), 4, 60_000);
        let manager = open();
        manager.mount_space(
            "a",
            import_graph_edges(Some(3), &[(0, 1, 3.)], true)?,
            1,
            None,
            None,
        )?;
        let original = manager.get_or_wake_space("a")?;
        let view = original.load();
        assert!(manager.hibernate_space("a")?);
        let first = store.list_space_manifests()?.remove(0);
        let old = std::path::Path::new(&first.ipc_prefix);
        assert!(old.with_extension("edges.arrow").exists());
        assert!(original.apply_delta(2, &[], &[(0, 1)], &[], None).is_err());
        let woken = manager.get_or_wake_space("a")?;
        woken.apply_delta(2, &[], &[(0, 1)], &[], None)?;
        // Inability to acquire the workspace must leave the generation and ID map intact.
        let owner = old.with_file_name("owner");
        let marker = fs::read(&owner)?;
        fs::write(&owner, b"wrong identity")?;
        assert!(manager.hibernate_space("a").is_err());
        assert!(Arc::ptr_eq(&manager.get_or_wake_space("a")?, &woken));
        assert_eq!(store.list_space_manifests()?, std::slice::from_ref(&first));
        assert_eq!(store.get_watermark("a")?.map(|w| w.last_seq_id), Some(1));
        fs::write(&owner, marker)?;
        assert_eq!(open().space_info("a")?.applied_seq, 1);
        assert!(manager.hibernate_space("a")?);
        assert!(!old.with_extension("edges.arrow").exists());
        let second = store.list_space_manifests()?.remove(0);
        assert_ne!(first.ipc_prefix, second.ipc_prefix);
        assert_eq!(
            store.get_watermark("a")?.and_then(|w| w.snapshot_path),
            Some(second.ipc_prefix.clone())
        );
        drop(manager);
        let recovered = open();
        let current = recovered.get_or_wake_space("a")?.load();
        assert_eq!((current.applied_seq, current.base.num_edges()), (2, 0));
        assert_eq!(view.base.num_edges(), 1);
        assert!(recovered.unmount_space("a")?);
        assert_eq!(
            store.get_watermark("a")?.and_then(|w| w.snapshot_path),
            None
        );
        assert!(
            !std::path::Path::new(&second.ipc_prefix)
                .with_extension("indptr.arrow")
                .exists()
        );
        let unrelated = root.join("unrelated");
        fs::write(unrelated.with_extension("edges.arrow"), b"sentinel")?;
        store.save_space_manifest(&StoredSpaceManifest {
            ipc_prefix: unrelated.to_string_lossy().into_owned(),
            ..second
        })?;
        assert!(!open().unmount_space("a")?);
        assert_eq!(
            fs::read(unrelated.with_extension("edges.arrow"))?,
            b"sentinel"
        );
        Ok(())
    })();
    fs::remove_dir_all(root)?;
    result
}

#[test]
fn hibernated_counts_roundtrip_from_ipc_index_without_loading_edges() -> Result<()> {
    let root = crate::artifact::staging_dir(&std::env::temp_dir())?;
    {
        let store = LocalMetaStore::open(&root.join("restart.redb"))?;
        let open = || SpaceManager::new(root.join("spaces"), Some(store.clone()), 4, 60_000);
        let manager = open();
        let base = import_graph_edges(Some(3), &[(0, 1, 2.), (1, 1, 3.)], false)?;
        manager.mount_space("a", base, 10, None, None)?;
        assert!(manager.hibernate_space("a")?);
        drop(manager);
        let recovered = open();
        let description = recovered.space_info("a")?;
        assert!(description.hibernated);
        assert_eq!(description.resident_bytes, 0);
        assert_eq!(
            (
                description.num_edges,
                description.logical_num_edges,
                description.num_self_loops
            ),
            (3, 2, 1)
        );
        assert_eq!(description.applied_seq, 10);
        let mut manifest = store.list_space_manifests()?.remove(0);
        manifest.num_edges += 1;
        store.save_space_manifest(&manifest)?;
        assert!(open().space_info("a").is_err());
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn managed_delta_validates_before_publishing_names_and_progress() -> Result<()> {
    use crate::{DeltaKeys, MicroDeltaSegment, PgDeltaRow};
    let root = crate::artifact::staging_dir(&std::env::temp_dir())?;
    {
        let store = LocalMetaStore::open(&root.join("catalog.redb"))?;
        let manager = SpaceManager::new(root.join("spaces"), Some(store.clone()), 4, 60_000);
        store.intern_space_nodes("dictionary", &["alpha", "beta"])?;
        assert_eq!(
            manager.resolve_space_nodes("dictionary", &[1, 0, 9])?,
            ["beta", "alpha", ""]
        );
        let numeric = import_graph_edges(Some(3), &[(0, 1, 1.)], false)?;
        manager.mount_space("a", numeric.clone(), 10, None, None)?;
        let space = manager.get_or_wake_space("a")?;
        let parent = space.load();
        let upsert = PgDeltaRow {
            seq_id: 11,
            src_key: "1".into(),
            dst_key: "new".into(),
            weight: 2.,
            edge_type: 2,
            timestamp_ms: Some(12),
            is_deleted: false,
        };
        let apply = |rows: &[PgDeltaRow]| manager.apply_external_delta_rows("a", rows);
        let invalid = PgDeltaRow {
            weight: f32::NAN,
            ..upsert.clone()
        };
        assert!(apply(&[invalid]).is_err());
        assert!(Arc::ptr_eq(&space.load(), &parent));
        assert_eq!(store.num_space_nodes("a")?, 0);
        assert_eq!(store.get_watermark("a")?.map(|wm| wm.last_seq_id), Some(10));

        // Remove wins even if the query returns the earlier upsert last.
        let deleted = PgDeltaRow {
            seq_id: 12,
            src_key: "new".into(),
            dst_key: "1".into(),
            is_deleted: true,
            ..upsert.clone()
        };
        apply(&[deleted, upsert.clone()])?;
        let next = space.load();
        assert_eq!(next.edge_counts().logical, 1);
        assert_eq!(next.applied_seq, 12);
        assert_eq!(next.lookup_node_id("new"), Some(3));
        assert_eq!(store.export_space_names("a")?, ["0", "1", "2", "new"]);
        assert!(apply(&[upsert]).is_err());
        let mut keys = DeltaKeys::new(&parent);
        keys.resolve("orphan")?;
        let segment = MicroDeltaSegment::build(13, &[], &[], &[], false)?;
        assert!(
            manager
                .commit_delta(
                    &space,
                    &parent,
                    segment,
                    keys,
                    false,
                    &crate::CancellationToken::default()
                )
                .is_err()
        );
        assert!(Arc::ptr_eq(&next, &space.load()));
        assert_eq!(store.lookup_space_id("a", "orphan")?, None);
        // A duplicate key late in the transaction rolls back the first insert too.
        let invalid: Vec<String> = ["0", "1", "2", "new", "orphan", "1"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert!(store.publish_delta("a", 13, 4, Some(&invalid)).is_err());
        assert_eq!(store.get_watermark("a")?.map(|wm| wm.last_seq_id), Some(12));
        assert_eq!(store.lookup_space_id("a", "orphan")?, None);

        manager.mount_space("a", numeric, 20, None, None)?;
        assert!(space.compact(true, 0.1, 1, Some(&store), None).is_err());
        assert!(space.apply_delta(21, &[], &[(0, 1)], &[], None).is_err());
        let segment = MicroDeltaSegment::build(21, &[], &[], &[], false)?;
        assert!(
            manager
                .commit_delta(
                    &space,
                    &next,
                    segment,
                    DeltaKeys::new(&next),
                    false,
                    &crate::CancellationToken::default()
                )
                .is_err()
        );
        assert_eq!(store.num_space_nodes("a")?, 0);
        assert_eq!(store.get_watermark("a")?.map(|wm| wm.last_seq_id), Some(20));
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn recovered_checkpoint_does_not_see_uncheckpointed_node_names() -> Result<()> {
    let root = crate::artifact::staging_dir(&std::env::temp_dir())?;
    {
        let store = LocalMetaStore::open(&root.join("catalog.redb"))?;
        let open = || SpaceManager::new(root.join("spaces"), Some(store.clone()), 4, 60_000);
        let mgr = open();
        let graph = import_graph_edges(Some(2), &[(0, 1, 1.)], true)?
            .with_node_names(Some(vec!["a".into(), "b".into()]))?;
        mgr.mount_space("s", graph, 1, None, None)?;
        assert!(mgr.hibernate_space("s")?);
        let row = crate::PgDeltaRow {
            seq_id: 2,
            src_key: "b".into(),
            dst_key: "c".into(),
            weight: 1.,
            edge_type: 1,
            timestamp_ms: None,
            is_deleted: false,
        };
        let tail = crate::PgDeltaRow {
            dst_key: "d".into(),
            ..row.clone()
        };
        mgr.apply_external_delta_rows("s", &[row.clone(), tail.clone()])?;
        assert_eq!(mgr.resolve_space_nodes("s", &[0, 1, 2])?, ["a", "b", "c"]);
        drop(mgr);
        let recovered = open();
        assert_eq!(recovered.space_info("s")?.applied_seq, 1);
        assert_eq!(
            recovered.resolve_space_nodes("s", &[0, 1, 2])?,
            ["a", "b", ""]
        );
        let conflict = crate::PgDeltaRow {
            dst_key: "wrong".into(),
            ..row.clone()
        };
        assert!(
            recovered
                .apply_external_delta_rows("s", &[conflict, tail.clone()])
                .is_err()
        );
        assert_eq!(recovered.space_info("s")?.applied_seq, 1);
        assert_eq!(store.lookup_space_id("s", "wrong")?, None);
        recovered.apply_external_delta_rows("s", &[row, tail])?;
        assert_eq!(
            recovered.resolve_space_nodes("s", &[0, 1, 2])?,
            ["a", "b", "c"]
        );
        assert!(recovered.hibernate_space("s")?);
        assert_eq!(open().space_info("s")?.applied_seq, 2);
    }
    fs::remove_dir_all(root)?;
    Ok(())
}
