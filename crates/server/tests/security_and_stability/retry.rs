//! Byte-budgeted LRU `mmap` hibernation and collision-free snapshot recovery across restarts.

use super::*;

#[test]
fn test_collision_free_hibernation_memory_budget_and_restart_recovery() -> TestResult {
    let tmp = TempTestDir::new("hibernate_recovery")?;
    let cache_dir = tmp.path.join("spaces_cache");
    std::fs::create_dir_all(&cache_dir)?;

    let meta_path = tmp.path.join("recovery.redb");
    let use_redb = has_redb_backend();

    // 1. Collision test: `"tenant_a:space_1"` vs `"tenant_a_space:1"` share identical alphanumeric
    //    sanitization (`tenant_a_space_1`) and MUST NOT overwrite each other's hibernated IPC files!
    let csr_two = CsrGraph::from_edges(Some(2), &[(0, 1, 1.0)], true)?;
    let csr_four = CsrGraph::from_edges(Some(4), &[(0, 1, 1.0), (1, 2, 2.0), (2, 3, 3.0)], true)?;

    {
        let meta_store = if use_redb {
            Some(LocalMetaStore::open(&meta_path)?)
        } else {
            None
        };
        let mgr = SpaceManager::new(cache_dir.clone(), meta_store, 16, 1_800_000);
        mgr.mount_space("tenant_a:space_1", csr_two, 101, None, None)?;
        mgr.mount_space("tenant_a_space:1", csr_four, 202, None, None)?;

        assert!(mgr.hibernate_space("tenant_a:space_1")?);
        assert!(mgr.hibernate_space("tenant_a_space:1")?);

        let woke_a = mgr.get_or_wake_space("tenant_a:space_1")?;
        let woke_b = mgr.get_or_wake_space("tenant_a_space:1")?;
        assert_eq!(woke_a.load().effective_num_nodes, 2);
        assert_eq!(woke_a.applied_seq(), 101);
        assert_eq!(woke_b.load().effective_num_nodes, 4);
        assert_eq!(woke_b.applied_seq(), 202);

        // Re-hibernate `"tenant_a:space_1"` before dropping `mgr` to simulate daemon restart:
        assert!(mgr.hibernate_space("tenant_a:space_1")?);
    }

    // 2. Restart auto-recovery test (when `redb` feature is compiled in):
    if use_redb {
        let reopened_store = Some(LocalMetaStore::open(&meta_path)?);
        let recovered_mgr = SpaceManager::new(cache_dir.clone(), reopened_store, 16, 1_800_000);
        let spaces = recovered_mgr.list_spaces()?;
        let found = spaces
            .iter()
            .find(|s| s.space_id == "tenant_a:space_1")
            .ok_or("hibernated space 'tenant_a:space_1' was not auto-recovered after restart")?;
        assert!(found.hibernated);
        assert_eq!(found.applied_seq, 101);

        let woke_after_restart = recovered_mgr.get_or_wake_space("tenant_a:space_1")?;
        assert_eq!(woke_after_restart.load().effective_num_nodes, 2);
    }

    // 3. Byte-budgeted LRU hibernation (`--max-resident-bytes`) anti-OOM test:
    let edges_big: Vec<(u32, u32, f32)> = (0..2_000_u32)
        .map(|i| (i, (i + 1) % 2_000, 1.0_f32))
        .collect();
    let csr_big = CsrGraph::from_edges(Some(2_000), &edges_big, true)?;
    let single_bytes = csr_big.estimated_heap_bytes();
    assert!(single_bytes >= 2_000 * 8);

    // Budget allows ~1.5x of one graph, so mounting a second graph MUST hibernate the first to mmap!
    let budget_mgr = SpaceManager::with_memory_budget(
        cache_dir,
        None,
        64,
        Some(single_bytes + single_bytes / 2),
        1_800_000,
    );
    budget_mgr.mount_space("mem_s1", csr_big.clone(), 1, None, None)?;
    assert!(!budget_mgr.space_info("mem_s1")?.hibernated);

    budget_mgr.mount_space("mem_s2", csr_big, 2, None, None)?;
    let s1_info = budget_mgr.space_info("mem_s1")?;
    let s2_info = budget_mgr.space_info("mem_s2")?;
    assert!(
        s1_info.hibernated,
        "oldest space 'mem_s1' must automatically hibernate to mmap when resident bytes exceed --max-resident-bytes"
    );
    assert_eq!(s1_info.resident_bytes, 0);
    assert!(!s2_info.hibernated);
    assert!(budget_mgr.resident_memory_bytes() <= single_bytes + single_bytes / 2);

    // Waking `mem_s1` must preserve all 2,000 nodes & edges AND evict `mem_s2` to stay under budget:
    let woke_s1 = budget_mgr.get_or_wake_space("mem_s1")?;
    assert_eq!(woke_s1.load().effective_num_nodes, 2_000);
    budget_mgr.enforce_memory_budget(Some("mem_s1"))?;
    assert!(budget_mgr.space_info("mem_s2")?.hibernated);

    Ok(())
}
